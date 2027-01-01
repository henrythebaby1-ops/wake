"""Live reconstruction: a fast camera tracker plus a slower neural mapper.

* The tracker follows image features on every video frame and solves the camera pose (CPU, ms).
* The mapper runs the neural model on (current keyframe, new frame), places the new frame in the
  world and adds only the surface that is not there yet. Keyframes are kept for the whole session,
  so what the camera has passed stays in the world.
* Returning to a known place is recognised, and accumulated drift is spread back along the path.

Each keyframe stores points in its own camera frame and one 4x4 similarity M (world <- keyframe).
"""
import copy
import queue
import json
import threading
import time
import traceback
from collections import deque

import cv2
import mlx.core as mx
import numpy as np
import psutil

from . import fuse, people
from .coach import Coach
from .model import CACHE, MODELS, Model

LONG, SHORT = 640, 480                      # tracking image size
CONF = {"full": 2.5, "null": 2.5}                        # least confidence worth showing; 1.6 for the rest
PHI = .78                                   # typical phone main camera: focal length / long side
LENS = CACHE / "wake-lenses.json"           # focal lengths learned per phone
FLIP = np.diag([1., -1., -1.])              # camera (y down, z forward) -> world (y up)


def apply(M, p):
    return p @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32)


def rays(w, h, f):
    """Unit-depth viewing ray of every pixel."""
    u, v = np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f)
    return np.stack([u, v, np.ones_like(u)], -1).astype(np.float32)


def normals(p):
    """Unit surface normals facing the camera, as int8."""
    q = cv2.GaussianBlur(p, (0, 0), 1.6)
    n = np.cross(cv2.Sobel(q, cv2.CV_32F, 0, 1, ksize=3), cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3))
    n *= np.where((n * p).sum(-1, keepdims=True) > 0, -1, 1)
    return np.round(n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9) * 127).astype(np.int8)


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def quat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def expm(A):
    """Matrix exponential of a small matrix."""
    k = max(0, int(np.ceil(np.log2(np.abs(A).sum(1).max() + 1e-12))) + 4); A = A / 2 ** k; X = term = np.eye(len(A))
    for i in range(1, 12): term = term @ A / i; X = X + term
    for _ in range(k): X = X @ X
    return X


def logm(M):
    """Matrix logarithm: take square roots until M is close to the identity, then use the series."""
    k = 0; I = np.eye(len(M))
    while np.abs(M - I).sum(1).max() > .05 and k < 40:
        Y, Z = M, I                                       # Denman-Beavers square root
        for _ in range(30): Y, Z = (Y + np.linalg.inv(Z)) / 2, (Z + np.linalg.inv(Y)) / 2
        M = Y; k += 1
    A = M - I; X, P = 0 * I, I
    for i in range(1, 16): P = P @ A; X = X - (-1) ** i * P / i
    return X * 2 ** k


def scale_of(M):
    return float(np.cbrt(np.linalg.det(M[:3, :3])))


def rigid(M):
    """The similarity without its scale."""
    T = M.copy(); T[:3, :3] /= scale_of(M)
    return T


class Frame:
    def __init__(self, bgr, portrait, meta, raw=None):
        tw, th = (SHORT, LONG) if portrait else (LONG, SHORT)
        h, w = bgr.shape[:2]
        r = max(tw / w, th / h)
        cw, ch = min(w, round(tw / r)), min(h, round(th / r)); x, y = (w - cw) // 2, (h - ch) // 2
        self.raw, self.crop = raw, (y, y + ch, x, x + cw)
        self.bgr = cv2.resize(bgr[y:y+ch, x:x+cw], (tw, th), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        self.gray = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY)
        self.unit = r * max(w, h)           # focal in tracking pixels = phi * unit
        self.meta, self.time = meta, time.time()
        self.T = self.ref = None; self.n = 0; self.left = 0.; self.turn = 0.   # tracked pose, relative to keyframe ref
        self.sharp = float(cv2.Laplacian(self.gray[::2, ::2], cv2.CV_32F).var())

    def photo(self):
        """The sharpest picture there is of this view, as JPEG, with the same edges as bgr."""
        im = self.bgr
        if self.raw is not None:
            a, b, c, d = self.crop; im = cv2.imdecode(np.frombuffer(self.raw, np.uint8), 1)[a:b, c:d]
        r = 960 / max(im.shape[:2])
        if r < 1: im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", im, [1, 90])[1]

    def rgb(self, w, h):
        return np.ascontiguousarray(cv2.resize(self.bgr, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1])


class Keyframe:
    def __init__(self, i, frame, f, M, pts, ok, feat, model):
        self.id, self.gray, self.f, self.M, self.time = i, frame.gray, f, M, frame.time
        self.t = frame.meta.get("t")
        self.pts, self.ok, self.feat, self.model = pts, ok, feat, model
        self.jpg, self.wh = frame.photo(), frame.gray.shape[::-1]
        self.shown = self.colors = self.rad = self.votes = None
        self.kp = self.desc = self.kp3 = self._w = None
        self.q, self.solid = frame.meta.get("q"), False   # phone orientation; whether the pose came from feature tracks

    def ok_at(self, w, h):
        return self.ok if self.ok.shape == (h, w) else cv2.resize(self.ok.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    def world(self):
        if self._w is None: self._w = apply(self.M, self.shown)
        return self._w

    def set_pose(self, M):
        self.M, self._w = M, None


class Engine:
    def __init__(self, emit, key="small", threads=True):
        self.emit, self.want, self.model = emit, key, None
        self.lock = threading.RLock()
        self.cv = threading.Condition()
        self.inbox = None
        self.orb = cv2.ORB_create(900, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.carve = True; self.alone, self.sweep = False, False           # alone: leave people out; sweep: look through the pictures so far
        self.proc = psutil.Process()
        self.times, self.ttimes, self.arrive = deque(maxlen=20), deque(maxlen=40), deque(maxlen=60)
        self.epoch, self.recall, self.used = 0, None, None; self.coach = Coach(self)
        self.reset()
        self.running = True
        if not threads: return                                      # the browser version calls each part itself
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self._track_loop, self._map_loop, self._loop_loop)]
        for t in self.threads: t.start()

    # ---------------------------------------------------------------- public
    def submit(self, jpg, meta=None):
        self.arrive.append(time.time())
        with self.cv:
            self.inbox = (jpg, meta or {}); self.cv.notify_all()

    def reset(self):
        with self.lock:
            self.epoch += 1
            self.kfs, self.ref, self.portrait = [], None, None
            self.phi, self.turns, self.device, self.track, self.latest, self.request = None, [], None, None, None, False
            self.state, self.lost, self.path = "waiting", 0, []
            self.recent = deque(maxlen=110); self.tried = set()     # the last few seconds of video, to catch up from
            self.loops, self.last_loop, self.spin, self.misses, self.sharp, self.points = 0, -99, 0, 0, 0., 0; self.recall = None; self.finished, self.done_at, self.asked, self.wanted = None, 0, False, False; self.best, self.fine = False, {}
        self.coach.clear(); self.emit("reset", {})

    def set_model(self, key):
        if key in MODELS: self.want = key

    def stop(self):
        self.running = False
        with self.cv: self.cv.notify_all()

    def snapshot(self):
        """Everything a newly opened viewer needs."""
        with self.lock:
            return [(k, np.flatnonzero(k.votes >= 2).astype(np.uint32)) for k in self.kfs], list(self.path)

    def stats(self):
        now = time.time(); idle = now - (self.arrive[-1] if self.arrive else 0)
        return dict(state="paused" if idle > 2.5 and self.state != "waiting" else self.state,
                    model=self.model.key if self.model else None, want=self.want,
                    model_ms=round(float(np.median(self.times))) if self.times else None,
                    track_ms=round(float(np.median(self.ttimes)), 1) if self.ttimes else None,
                    fps=round(sum(now - t < 2 for t in list(self.arrive)) / 2, 1),
                    keyframes=len(self.kfs), points=int(self.points), loops=self.loops, coma=self.coach.thing(), people=self.alone, room=self.coach.room(),
                    gpu_gb=round((mx.get_active_memory() + mx.get_cache_memory()) / 1e9, 2),
                    ram_gb=round(self.proc.memory_info().rss / 1e9, 2),
                    free_gb=round(psutil.virtual_memory().available / 1e9, 1))

    # ---------------------------------------------------------------- tracker
    def _track_loop(self):
        while self.running:
            with self.cv:
                while self.inbox is None and self.running: self.cv.wait(.5)
                item, self.inbox = self.inbox, None
            if item is None: continue
            self._see(item)
            with self.cv: self.cv.notify_all()

    def _see(self, item):
        """Track the camera in one video frame."""
        t, epoch = time.perf_counter(), self.epoch
        try:
            bgr = cv2.imdecode(np.frombuffer(item[0], np.uint8), cv2.IMREAD_COLOR)
            if bgr is None: return
            if self.portrait is None: self.portrait = bgr.shape[0] > bgr.shape[1]
            fr = Frame(bgr, self.portrait, item[1], item[0])
            if len(item) > 2: fr.time = item[2]                      # it waited in line
            self._track(fr)
            self.coach.frame(fr, self.P if fr.T is not None else None)
        except cv2.error:
            self.lost += 1; return
        if epoch != self.epoch: return
        self.latest = fr; self.recent.append(fr)
        self.ttimes.append((time.perf_counter() - t) * 1e3)

    def _seed(self, kf):
        """Trackable corners of a keyframe with their 3D positions."""
        h, w = kf.pts.shape[:2]; H, W = kf.gray.shape
        mask = cv2.resize(kf.ok.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
        p = cv2.goodFeaturesToTrack(kf.gray, 380, .006, 11, mask=mask)
        if p is None: return None
        p = p.reshape(-1, 2); ix = np.clip(((p + .5) * [w / W, h / H]).astype(int), 0, [w - 1, h - 1])
        return dict(kf=kf, gray=kf.gray, px=p.astype(np.float32), p3=kf.pts[ix[:, 1], ix[:, 0]].astype(np.float32),
                    start=p.astype(np.float32), n0=len(p), T=np.eye(4))

    def _track(self, fr):
        f = (self.phi or .8) * fr.unit; H, W = fr.gray.shape
        with self.lock:
            ref, tr = self.ref, self.track
            if ref is None or self.phi is None: return
            fresh = tr is None or tr["kf"] is not ref
            guess = None
            if fresh:
                old, tr = tr, self._seed(ref)
                if tr is None and not self.coach.sleepy: self.lost += 1; self.request = True; return
                if tr is None: tr = dict(kf=ref, gray=ref.gray, px=np.zeros((0, 2), np.float32), p3=np.zeros((0, 3), np.float32), start=np.zeros((0, 2), np.float32), n0=0, T=np.eye(4)); fresh = False
                if old is not None and self.lost == 0:   # where the camera is now, seen from the new keyframe
                    C = np.linalg.inv(old["T"]); C[:3, 3] *= scale_of(old["kf"].M)
                    G = rigid(old["kf"].M) @ C                       # world <- camera
                    G = np.linalg.inv(np.linalg.inv(rigid(ref.M)) @ G); G[:3, 3] /= scale_of(ref.M)
                    tr["T"] = G
                q = tr["p3"] @ tr["T"][:3, :3].T + tr["T"][:3, 3]
                guess = (q[:, :2] / np.maximum(q[:, 2:], 1e-3) * f + [W / 2, H / 2]).astype(np.float32)
                bad = (q[:, 2] < 1e-3) | (abs(guess - tr["px"]).max(1) > 250); guess[bad] = tr["px"][bad]
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        lk = dict(winSize=(21, 21), maxLevel=4, criteria=(3, 20, .03))
        if fresh:                                       # walk the new corners through the frames since that keyframe
            between = [g for g in list(self.recent) if g.time > ref.time]
            if len(between) > 1:
                gray, p, live = tr["gray"], tr["px"].reshape(-1, 1, 2), np.ones(len(tr["px"]), bool)
                for g in between[1::max(2, len(between) // 5)]:
                    p, st, _ = cv2.calcOpticalFlowPyrLK(gray, g.gray, p, None, **lk); live &= st.ravel() > 0; gray = g.gray
                if live.sum() >= 12:
                    tr.update(gray=gray, px=p.reshape(-1, 2)[live], p3=tr["p3"][live], start=tr["start"][live]); guess = None
        px = tr["px"].reshape(-1, 1, 2); few = len(px) < 4
        if few: px = np.full((4, 1, 2), 9, np.float32); tr = dict(tr, px=px[:, 0], p3=np.ones((4, 3), np.float32), start=px[:, 0])          # nothing to follow: fails below
        if guess is not None and not few:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(tr["gray"], fr.gray, px, guess.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(tr["gray"], fr.gray, px, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(fr.gray, tr["gray"], nxt, px.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        nxt, back = nxt.reshape(-1, 2), back.reshape(-1, 2)
        ok = (st.ravel() > 0) & (st2.ravel() > 0) & (np.linalg.norm(back - tr["px"], axis=1) < 1.5) & \
            (nxt > 2).all(1) & (nxt < [W - 3, H - 3]).all(1)
        good = False
        if ok.sum() >= 12:
            r0, t0 = cv2.Rodrigues(tr["T"][:3, :3])[0], tr["T"][:3, 3:].copy()
            done, r, t, inl = cv2.solvePnPRansac(tr["p3"][ok].astype(np.float64), nxt[ok].astype(np.float64), K, None, r0, t0, True,
                                                 iterationsCount=80, reprojectionError=5., confidence=.999, flags=cv2.SOLVEPNP_ITERATIVE)
            if done and inl is not None and len(inl) >= max(12, .35 * ok.sum()):
                T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0]; T[:3, 3] = t.ravel()
                keep = np.flatnonzero(ok)[inl.ravel()]
                # one video frame cannot teleport the camera
                step = np.linalg.norm(np.linalg.inv(T)[:3, 3] - np.linalg.inv(tr["T"])[:3, 3])
                if fresh or step < .35 * np.median(tr["p3"][:, 2]) + .05:
                    good = True
                    tr = dict(tr, T=T, gray=fr.gray, px=nxt[keep], p3=tr["p3"][keep], start=tr["start"][keep])
        with self.lock:
            if self.ref is not ref: return          # a new keyframe arrived meanwhile: the next frame re-seeds
            if not good:
                self.lost += 1; T = self._swing(ref, fr.meta) if self.coach.sleepy else None
                if T is None:
                    self.request = True
                    if self.lost > 4: self.state = "lost"
                    return
                # a blank wall or ceiling has nothing to follow, but the motion sensors still know the way it turned
                self.request = angle(T[:3, :3]) > max(9., self.apart); self.state = "tracking"; fr.T, fr.ref, fr.n, fr.left, fr.turn = T, ref, 0, 1., angle(T[:3, :3])
                self.P = rigid(ref.M @ np.linalg.inv(T)); blind = True
            else: blind = False
        if blind: self.emit("pose", dict(m=self.P, f=float(f), w=W, h=H, t=fr.meta.get("t"))); return
        with self.lock:
            if self.ref is not ref: return
            self.track, self.lost, self.state = tr, 0, "tracking"
            disp = np.median(np.linalg.norm(tr["px"] - tr["start"], axis=1)); left = len(tr["px"]) / max(tr["n0"], 1)
            gone = np.linalg.norm(np.linalg.inv(tr["T"])[:3, 3]) / max(float(np.median(tr["p3"][:, 2])), 1e-6)
            self.request = bool(angle(tr["T"][:3, :3]) > self.apart or gone > self.apart / 55 or (len(tr["px"]) < 32 and not self.coach.sleepy)) if self.apart else bool(disp > .055 * LONG or left < .6)
            fr.T, fr.ref, fr.n, fr.left, fr.turn = tr["T"], ref, len(tr["px"]), left, angle(tr["T"][:3, :3])
            P = self.P = rigid(ref.M @ np.linalg.inv(tr["T"]))
        self.emit("pose", dict(m=P, f=float(f), w=W, h=H, t=fr.meta.get("t")))

    # ---------------------------------------------------------------- mapper
    def _map_loop(self):
        while self.running:
            with self.cv:
                if not self._wanted(): self.cv.wait(.05)
            self._map_next()

    def _wanted(self): return self.latest is not self.used and (self.request or self.ref is None)

    def _map_next(self):
        """Map one frame if there is one worth mapping."""
        self._ensure_model()
        if self.sweep: self.sweep = False; self._clear_people(); return True
        fr = self.latest
        if self.model is None or fr is None or not self._wanted(): return False
        self.used = fr
        if self.ref is not None:
            if self.lost > 2: fr = self._catch_up(fr)
            elif (fr.turn > 22 or fr.left < .4) and not (self.apart and self.refused is self.ref):                 # turning fast: do not skip past the overlap
                ref = self.ref
                fr = next((g for g in reversed(list(self.recent)) if g.ref is ref and g.turn <= 22 and g.left >= .4 and g.time > ref.time + .05), fr)
        if self.state == "tracking" and self.ref is not None and fr.sharp < .45 * self.sharp:
            self.sharp *= .97; return False                    # motion blur: wait for a crisper frame
        self.sharp = .8 * (self.sharp or fr.sharp) + .2 * fr.sharp
        t = time.perf_counter()
        try:
            self._map(fr, self.epoch)
        except Exception:
            traceback.print_exc()                              # one bad frame must not end the session
        self.times.append((time.perf_counter() - t) * 1e3)
        return True

    def _catch_up(self, fr):
        """After losing track, continue from just after the last keyframe instead of from now."""
        ref = self.ref; gap = [g for g in list(self.recent) if g.time > ref.time + .1]
        for ahead in (.5, .25, .12, .8, 1.2):
            near = min(gap, key=lambda g: abs(g.time - ref.time - ahead), default=None)
            if near is not None and near.time not in self.tried and near.time < fr.time:
                self.tried.add(near.time); return near
        return fr

    def _ensure_model(self):
        m = self.model
        portrait = self.portrait if self.portrait is not None else (m.portrait if m else True)
        if m and m.key == self.want:
            if m.portrait != portrait: m.orient(portrait)
            return
        key = self.want
        self.emit("loading", dict(model=key))
        self.model = m = None; mx.clear_cache()
        try:
            new = Model(key, portrait)
            f = new.encode(np.zeros((new.h, new.w, 3), np.uint8)); new.decode(f, f)
            self.model = new; self.emit("loaded", dict(model=key))
        except Exception as e:
            traceback.print_exc()
            self.emit("error", dict(message=f"Could not load {MODELS[key]['label']}: {e}"))
            if key == "small": time.sleep(3)
            self.want = "small"
        self.times.clear()

    def _feat(self, kf):
        m = self.model
        if kf.feat is None or kf.model != (m.key, m.portrait):
            img = cv2.resize(cv2.imdecode(kf.jpg, 1), (m.w, m.h), interpolation=cv2.INTER_AREA)
            kf.feat, kf.model = m.encode(np.ascontiguousarray(img[..., ::-1])), (m.key, m.portrait)
        return kf.feat

    # The networks predict good depth but guess the lens poorly, so the focal length comes from
    # the phone: visual rotation between keyframes must match what its motion sensors report.
    def _lens(self, meta):
        self.device = str(meta.get("device") or "")[:64]; self.turns = []
        try: self.phi = float(json.loads(LENS.read_text())[self.device])
        except (OSError, ValueError, KeyError): self.phi = PHI

    def _calibrate(self, kf):
        """Compare the turn since an earlier keyframe with the motion sensors."""
        try: now = quat(kf.q)
        except (TypeError, ValueError): return
        for old in reversed(self.kfs[-9:-1]):
            if old.q is None or not old.solid: return
            sensed = angle(quat(old.q).T @ now)
            if sensed < 14: continue
            seen = angle(rigid(old.M)[:3, :3].T @ rigid(kf.M)[:3, :3])
            if .6 < seen / sensed < 1.6: self.turns.append(seen / sensed)
            break
        t = np.array(self.turns[-40:])
        if len(t) >= 8 and np.median(abs(t - np.median(t))) < .05:
            # seen angle ~ 1/phi, so a visual turn that is too large means phi is too small
            new = float(np.clip(self.phi * np.median(t), .55, 1.3))
            if abs(new / self.phi - 1) > .015: self.phi = new; self.turns = []; self._save_lens()

    # The phone's own orientation is slightly noisy but does not drift with distance walked.
    def _sensed(self, a, b):
        """Rotation of keyframe b in the frame of a according to the phone, or None."""
        try: return quat(a.q).T @ quat(b.q)
        except (TypeError, ValueError): return None

    def _steady(self, kf):
        """Pull a new keyframe's heading gently towards the phone's orientation."""
        S = self._sensed(self.kfs[0], kf)
        if S is None: return
        R = rigid(kf.M)[:3, :3]; E = cv2.Rodrigues(rigid(self.kfs[0].M)[:3, :3] @ S @ R.T)[0]
        deg = np.degrees(np.linalg.norm(E))
        if not deg > .3 or deg > 60: return
        D = np.eye(4); D[:3, :3] = cv2.Rodrigues(E * min(.35, 1.5 / deg))[0]
        c = kf.M[:3, 3].copy(); D[:3, 3] = c - D[:3, :3] @ c; kf.set_pose(D @ kf.M)

    def _save_lens(self):
        if not self.device: return
        try: d = json.loads(LENS.read_text())
        except (OSError, ValueError): d = {}
        d[self.device] = round(self.phi, 4); LENS.write_text(json.dumps(d))

    def _pair(self, kf, feat, f, track=None):
        """Place a new view relative to a keyframe. None if the two do not fit together."""
        m = self.model
        pk, ck, pn, cn = m.decode(self._feat(kf), feat)
        ref = kf.pts if kf.pts.shape[:2] == (m.h, m.w) else cv2.resize(kf.pts, (m.w, m.h), interpolation=cv2.INTER_NEAREST)
        w = ck > np.median(ck)
        ratio = ref[..., 2][w] / np.maximum(pk[..., 2][w], 1e-6)
        s = float(np.median(ratio)); fit = float(np.mean(abs(ratio / s - 1) < .15))
        # sideways scale the network used versus the real lens
        W, H = (SHORT, LONG) if m.portrait else (LONG, SHORT)
        r = rays(m.w, m.h, f * m.w / W); q = np.hypot(r[..., 0], r[..., 1]); q = q > .4 * q.max()
        wide = np.median((np.hypot(pk[..., 0], pk[..., 1]) / np.maximum(pk[..., 2] * np.hypot(r[..., 0], r[..., 1]), 1e-6))[q & w])
        pn = pn * np.array([s / wide, s / wide, s], np.float32)
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        T, inl = (track, 1.) if track is not None else (None, 0.)
        if T is None:
            yy, xx = np.nonzero((cn > np.percentile(cn, 35)) & (pn[..., 2] > 1e-3))
            if len(yy) < 200: return None
            sel = np.random.default_rng(0).choice(len(yy), min(1500, len(yy)), replace=False); yy, xx = yy[sel], xx[sel]
            px = np.stack([(xx + .5) * W / m.w, (yy + .5) * H / m.h], 1); p3 = pn[yy, xx].astype(np.float64)
            ok, rv, t, i = cv2.solvePnPRansac(p3, px, K, None, iterationsCount=100, reprojectionError=6., confidence=.999, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or i is None or len(i) < 50: return None
            i = i.ravel(); inl = len(i) / len(sel)
            rv, t = cv2.solvePnPRefineLM(p3[i], px[i], K, None, rv, t)
            T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = t.ravel()
        z = apply(T, pn)[..., 2]; raw = s
        # settle the depth scale on surface both views share
        p = apply(T, ref[::3, ::3][kf.ok_at(m.w, m.h)[::3, ::3]]); p = p[p[:, 2] > 1e-2]
        x = np.floor((p[:, 0] / p[:, 2] * f / W + .5) * m.w); y = np.floor((p[:, 1] / p[:, 2] * f / H + .5) * m.h)
        i = (x >= 0) & (y >= 0) & (x < m.w) & (y < m.h); p, x, y = p[i], x[i].astype(int), y[i].astype(int)
        agree = 0.
        if len(p) > 100:
            q = p[:, 2] / np.maximum(z[y, x], 1e-3); g = np.median(q); agree = float(np.mean(abs(q / g - 1) < .12))
            if .7 < g < 1.4:
                z = z * g; raw *= g; q = q / g; i = abs(q - 1) < .15
                # bend the new depth smoothly onto the surface that is already there, so walls do not double
                num, den = np.zeros((m.h, m.w), np.float32), np.zeros((m.h, m.w), np.float32)
                np.add.at(num, (y[i], x[i]), q[i] - 1); np.add.at(den, (y[i], x[i]), 1.)
                blur = lambda a: cv2.GaussianBlur(a, (0, 0), m.w / 22)
                z = z * (1 + blur(num) / (blur(den) + .02))
        return dict(T=T, pts=(r * z[..., None]).astype(np.float32), conf=cn, inliers=inl, fit=fit, agree=agree, cmed=float(np.median(cn)), size=float(raw))

    ARM = .4                                                    # metres from the person to the phone

    def _swing(self, ref, meta):
        """Sleepy: someone turns on the spot. The motion sensors know the turn, and the phone swings around the person: (camera now, seen from ref)."""
        try: S = quat(ref.q).T @ quat(meta.get("q"))
        except (TypeError, ValueError): return None
        R = rigid(ref.M)[:3, :3]; flat = lambda v: np.array([v[0], 0, v[2]]) / max(np.hypot(v[0], v[2]), .3); a, b = flat(R[:, 2]), flat((R @ S)[:, 2])
        T = np.eye(4); T[:3, :3] = S; T[:3, 3] = R.T @ (b - a) * self.ARM / scale_of(ref.M); return np.linalg.inv(T)

    def _room_pair(self, ref, feat, f, fr):
        """Place a view while the phone only turns. Matching pictures says little about distance then, so the size stays near what the network measures on its own."""
        T = self._swing(ref, fr.meta)
        if T is None or angle(T[:3, :3]) > 40: return None
        res = self._pair(ref, feat, f, T)
        if not res or res["cmed"] < CONF.get(self.model.key, 1.6) * .4: return None
        base = float(np.median([getattr(k, "size", 1.) for k in self.kfs])); got = res["size"]; want = base * float(np.clip(got / base, .5, 2.)) ** .3
        res["pts"] = res["pts"] * np.float32(want / got); res["size"] = want; return res

    def _fits(self, res, inliers=.5, fit=.45, conf=.8):
        return bool(res) and res["inliers"] > inliers and res["fit"] > fit and res["cmed"] > CONF.get(self.model.key, 1.6) * conf

    def _next_to(self, res, ref, fr):
        """A weaker match will do for a picture taken a moment after the keyframe: the camera cannot have gone far."""
        if not res: return False
        # looked at in turn, a view that matches the last one this well is right, however unsure the network is about a plain surface
        if self.apart and ref is self.ref and res["inliers"] > .55 and res["fit"] > .8 and res["agree"] > .75 and angle(res["T"][:3, :3]) < 30: return True
        if fr.time - ref.time > 1.4: return False
        T = np.linalg.inv(res["T"]); far = np.linalg.norm(T[:3, 3]) / max(float(np.median(ref.pts[..., 2][ref.ok])) if ref.ok.any() else 1., 1e-6)
        return res["inliers"] > .28 and res["fit"] > .85 and res["agree"] > .4 and res["cmed"] > CONF.get(self.model.key, 1.6) * .75 and angle(T[:3, :3]) < 45 and far < .5

    def _gravity(self, meta):
        try:
            up = np.asarray(meta.get("up"), float); n = float(np.linalg.norm(up)); assert up.shape == (3,) and .3 < n < 100
        except (TypeError, ValueError, AssertionError):
            return FLIP.copy()
        y = up / n; z = np.array([0, 0, -1.]) - y * -y[2]
        if np.linalg.norm(z) < .2: z = np.array([0, -1., 0]) + y * y[1]
        z /= np.linalg.norm(z); return np.stack([np.cross(y, z), y, z])

    def _map(self, fr, epoch):
        m = self.model
        rgb = fr.rgb(m.w, m.h)
        if rgb.shape[:2] != (m.h, m.w) or (fr.gray.shape[0] > fr.gray.shape[1]) != m.portrait: return
        if self.ref is None and fr.gray.std() < 12: return         # black or blank: no world can start here
        feat = m.encode(rgb)
        if self.ref is None:
            p, c, _, _ = m.decode(feat, feat)
            if np.median(c) < CONF.get(m.key, 1.6) * .75 or len(cv2.goodFeaturesToTrack(fr.gray, 60, .006, 11) if fr.gray.any() else ()) < 25: return
            with self.lock:
                if epoch != self.epoch: return
                self._lens(fr.meta)
                p = rays(m.w, m.h, self.phi * fr.unit * m.w / fr.gray.shape[1]) * p[..., 2:]
                M = np.eye(4); M[:3, :3] = self._gravity(fr.meta)
                self._add(fr, M, p, c, feat); self.state = "tracking"
            return
        f = self.phi * fr.unit
        ref = self.ref; track = fr.T if fr.ref is ref and fr.n >= 35 else None
        if self.coach.sleepy and fr.meta.get("q") is not None:
            near = [ref] if self._swing(ref, fr.meta) is not None and angle(self._swing(ref, fr.meta)[:3, :3]) <= 40 else sorted([k for k in self.kfs if k.q is not None], key=lambda k: angle(quat(k.q).T @ quat(fr.meta["q"])))[:1]
            for kf in near:
                res = self._room_pair(kf, feat, f, fr)
                if res is None: break
                if angle(res["T"][:3, :3]) < 5: self.request = False; return            # already have this view
                with self.lock:
                    if epoch != self.epoch: return
                    k = self._add(fr, kf.M @ np.linalg.inv(res["T"]), res["pts"], res["conf"], feat); k.size = res["size"]; self.lost, self.state = 0, "tracking"
                return
            self.misses += 1; self.refused = self.ref; return
        res = self._pair(ref, feat, f, track)
        if track is not None and res and res["agree"] < .5: track = None; res = self._pair(ref, feat, f)
        if not self._fits(res) and not self._next_to(res, ref, fr):
            # maybe the camera looks at some earlier part of the world
            for kf, *_ in self._similar(fr, [k for k in self.kfs if k is not ref], 2):
                res = self._pair(kf, feat, f); track = None
                try: S = quat(kf.q).T @ quat(fr.meta.get("q"))      # a look-alike place seldom matches the phone's heading too
                except (TypeError, ValueError): S = None
                if res and S is not None and angle(S.T @ res["T"][:3, :3].T) > 25: continue
                if self._fits(res, *((.5, .45) if S is not None else (.65, .55))): ref = kf; break
            else:
                self.misses += 1; self.refused = self.ref; return
        with self.lock:
            if epoch != self.epoch: return
            kf = self._add(fr, ref.M @ np.linalg.inv(res["T"]), res["pts"], res["conf"], feat)
            self.lost, self.state = 0, "tracking"
            kf.solid = track is not None and kf.id == ref.id + 1
            if kf.solid: self._calibrate(kf)
        self.recall = (kf, fr, feat, f, epoch)

    # keyframe insertion ------------------------------------------------
    def _add(self, fr, M, pts, conf, feat):
        m = self.model; h, w = conf.shape; z = pts[..., 2]
        thr = max(CONF.get(m.key, 1.6), .3 * float(np.median(conf)))
        inv = (1 / np.maximum(z, 1e-3)).astype(np.float32)
        bend = abs(cv2.Laplacian(inv, cv2.CV_32F, ksize=1)) * z    # zero on planes, large at silhouettes
        edge = cv2.dilate((bend > .035).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        good = (conf > thr) & ~edge & (z > 1e-2) & np.isfinite(z)
        who = self._people(fr.rgb(w, h))
        if who is not None: good &= ~who
        kf = Keyframe(len(self.kfs), fr, self.phi * fr.unit, M, pts.astype(np.float32), good, feat, (m.key, m.portrait))
        if self.kfs: self._steady(kf); M = kf.M
        fm = kf.f * w / fr.gray.shape[1]
        sure = conf > max(thr * 1.2, float(np.median(conf)) * .8)
        foot = z / fm; gap = np.maximum(abs(cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=1)), abs(cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=1))) / 2
        coarse = np.sqrt(foot * np.clip(cv2.blur(gap, (5, 5)), foot, foot * 12))      # detail a point carries: worse when far or seen at a slant
        rgb = fr.rgb(w, h).astype(np.float32); kf.gain = np.ones(3, np.float32)
        kf.tint = rgb[4::9, 4::9].astype(np.uint8)
        good = good & (cv2.blur(gap, (5, 5)) < foot * 9)                              # surface seen edge-on would only smear; a later view fills it
        new = good & ~self._cover(kf, good, z, sure, fm, coarse, rgb)
        new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0      # no stray slivers
        # random order lets the viewer draw any prefix as a coarser level of detail
        idx = np.random.permutation(np.flatnonzero(new))
        kf.shown = kf.pts.reshape(-1, 3)[idx]
        kf.colors = np.clip(rgb.reshape(-1, 3)[idx] * kf.gain, 0, 255).astype(np.uint8)
        kf.foot = coarse.reshape(-1)[idx].astype(np.float32)
        kf.normals = normals(kf.pts).reshape(-1, 3)[idx]
        kf.rad = np.clip(np.hypot(gap, foot) * .95, foot * .9, foot * 6).reshape(-1)[idx].astype(np.float32)   # drawn size closes gaps on slanted surfaces
        kf.votes = np.zeros(len(idx), np.uint8)
        kp, d = self.orb.detectAndCompute(fr.gray, None)
        if d is not None:
            p = np.array([k.pt for k in kp], np.float32)
            ix = np.clip((p * [w / fr.gray.shape[1], h / fr.gray.shape[0]]).astype(int), 0, [w - 1, h - 1]); q = good[ix[:, 1], ix[:, 0]]
            kf.kp, kf.desc, kf.kp3 = p[q], d[q], kf.pts[ix[q, 1], ix[q, 0]]
        self.kfs.append(kf); self.ref = kf; self.request = False
        self.points += len(idx); self.path.append(M[:3, 3].tolist())
        for old in self.kfs[-60:-40]: old.feat = None              # re-encoded from its image if ever needed again
        self.emit("chunk", dict(kf=kf, hidden=None))
        return kf

    def _people(self, rgb):
        """Where people are in a picture, or None."""
        if not self.alone: return None
        try: return people.mask(rgb)
        except Exception: traceback.print_exc(); self.alone = False; self.emit("error", "Wake could not load its people detector."); return None

    def _clear_people(self):
        """Take people out of everything mapped before the button was pressed."""
        found = 0
        for k in list(self.kfs):
            h, w = k.ok.shape; im = cv2.imdecode(np.frombuffer(k.jpg, np.uint8), 1)
            if im is None: continue
            who = self._people(cv2.cvtColor(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            if not self.alone: return
            if who is None: continue
            with self.lock:
                if k not in self.kfs: return
                found += 1; k.ok = k.ok & ~who; p = k.shown
                if len(p):
                    fm = k.f * w / k.wh[0]; x = np.clip(p[:, 0] / p[:, 2] * fm + w / 2, 0, w - 1).astype(int); y = np.clip(p[:, 1] / p[:, 2] * fm + h / 2, 0, h - 1).astype(int)
                    self._retire(k, np.flatnonzero(who[y, x] & (k.votes < 2)))
                if k.kp3 is not None and len(k.kp): g = ~who[np.clip(k.kp[:, 1] * h / k.wh[1], 0, h - 1).astype(int), np.clip(k.kp[:, 0] * w / k.wh[0], 0, w - 1).astype(int)]; k.kp, k.desc, k.kp3 = k.kp[g], k.desc[g], k.kp3[g]
        if found and len(self.kfs) >= 2: self.asked = True             # and build the finished surface again without them

    def _cover(self, kf, good, z, sure, fm, coarse, rgb):
        """Which pixels already exist in the world. Also retires points the new view sees through."""
        h, w = z.shape; cover = np.zeros((h, w), np.uint8)
        if not self.kfs or not good.any(): return cover > 0
        s = scale_of(kf.M); c = kf.M[:3, 3]; look = kf.M[:3, 2] / s; reach = float(np.percentile(z[good], 95)) * s
        def rank(k): return np.linalg.norm(k.M[:3, 3] - c) + reach * .3 * (1 - look @ k.M[:3, 2] / np.linalg.norm(k.M[:3, 2]))
        pick = self.kfs[-10:] + sorted(self.kfs[:-10], key=rank)[:14]
        inv = np.linalg.inv(kf.M); pairs = []
        zmin = cv2.erode(np.where(good, z, 0).astype(np.float32), np.ones((5, 5), np.uint8))
        for k in pick:
            if not len(k.shown): continue
            p = apply(inv, k.world()); zz = p[:, 2]
            i = np.flatnonzero((zz > .02) & (k.votes < 2)); p, zz = p[i], zz[i]
            x = np.floor(p[:, 0] / zz * fm + w / 2); y = np.floor(p[:, 1] / zz * fm + h / 2)
            ins = (x >= 0) & (y >= 0) & (x < w) & (y < h); i, zz = i[ins], zz[ins]; x, y = x[ins].astype(int), y[ins].astype(int)
            zn = z[y, x]
            fine = k.foot[i] * (scale_of(k.M) / s) < 1.8 * coarse[y, x]     # a clearly better view replaces old points
            close = abs(zz - zn) < .09 * zn
            m = close & (zn > 0)
            if m.sum() > 200: j = i[m][:4000]; pairs.append((k.colors[j].astype(np.float32), rgb[y[m], x[m]][:4000], np.log(np.linalg.norm(k.world()[j] - k.M[:3, 3], axis=1) / np.linalg.norm(k.world()[j] - c, axis=1))))
            same = close & fine; cover[y[same], x[same]] = 1
            # the same surface, first seen from afar: the closer look replaces it
            old = i[(abs(zz - zn) < .16 * zn) & ~fine & good[y, x]]
            if len(old): self._retire(k, old)
            if self.carve and k.id < kf.id - 1:
                hit = i[(zz < .8 * zmin[y, x]) & sure[y, x]]
                if len(hit):
                    k.votes[hit] += 1; self._retire(k, hit[k.votes[hit] >= 2])
        # phones change exposure and white balance all the time: match the colours of the surface both views share
        if pairs:
            a, b, far = (np.concatenate(p) for p in zip(*pairs)); v = (a.min(1) > 12) & (b.min(1) > 12) & (a.max(1) < 245) & (b.max(1) < 245)
            if v.sum() > 500:
                # things also look brighter from closer by; only the difference that has nothing to do with distance is the camera's
                q = np.log(a[v] / b[v]); X = np.stack([np.ones(v.sum()), np.clip(far[v], -1, 1)], 1); w = np.ones(len(q))
                for _ in range(4):
                    g = np.linalg.solve((X * w[:, None]).T @ X + np.diag([1e-3, .004 * len(q)]), (X * w[:, None]).T @ q); w = 1 / (1 + (np.abs(q - X @ g).mean(1) / .08) ** 2)
                # steps too small to see are left alone and forgotten slowly: added up over a long walk they would dim everything
                prev = [k for k in self.kfs[-3:] if k is not kf]; was = np.log(prev[-1].gain) if prev else np.zeros(3); step = g[0] - was; m = abs(step.mean())
                kf.gain = np.exp(np.clip(was * .96 + step * np.clip((m - .02) / .03, 0, 1), -.6, .6)).astype(np.float32)
        # close pinholes, then leave a thin overlap so seams do not show
        return cv2.erode(cv2.dilate(cover, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8)) > 0

    def _retire(self, k, idx):
        if not len(idx): return
        k.votes[idx] = 2; self.points -= len(idx); self.emit("hide", dict(id=k.id, idx=idx.astype(np.uint32)))

    # recognising places -------------------------------------------------
    def _similar(self, fr, kfs, top, limit=14, need=28, desc=None, at=None):
        """Earlier keyframes that share enough geometry-checked features with this frame."""
        if desc is None:
            kp, d = self.orb.detectAndCompute(fr.gray, None)
            if d is None: return []
            p = np.array([k.pt for k in kp], np.float32)
        else: p, d = desc
        if len(kfs) > limit:                                       # nearest ones, plus a rotating sample of the rest
            half = limit // 2; here = (at or self.ref).M[:3, 3]; near = sorted(kfs, key=lambda k: np.linalg.norm(k.M[:3, 3] - here))
            rest = near[half:]; self.spin += half
            kfs = near[:half] + [rest[(self.spin + i) % len(rest)] for i in range(min(half, len(rest)))]
        out = []; f = self.phi * fr.unit; H, W = fr.gray.shape; K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        for k in kfs:
            if k.desc is None or len(k.desc) < need or len(d) < need: continue
            mt = [x for x in self.bf.match(k.desc, d) if x.distance < 56]
            if len(mt) < need: continue
            a = k.kp3[[x.queryIdx for x in mt]].astype(np.float64); b = p[[x.trainIdx for x in mt]].astype(np.float64)
            ok, rv, tv, inl = cv2.solvePnPRansac(a, b, K, None, iterationsCount=150, reprojectionError=7., flags=cv2.SOLVEPNP_EPNP)
            if ok and inl is not None and len(inl) >= need: out.append((k, len(inl), rv, tv))
        return sorted(out, key=lambda x: -x[1])[:top]

    def _loop_loop(self):
        """Recognise earlier places in the background so mapping never waits for it."""
        while self.running:
            job, self.recall = self.recall, None
            try: self.coach.survey()
            except Exception: traceback.print_exc()
            if job is None:
                if self.due():
                    try:
                        epoch = self.epoch
                        for f in self.finishing():
                            if epoch != self.epoch: break           # the world was erased meanwhile
                            self.emit("finishing", dict(f=round(f, 2), what=self.doing))
                        self.emit("finishing", dict(f=None, ok=True))
                    except Exception: traceback.print_exc(); self.emit("finishing", dict(f=None))
                time.sleep(.05); continue
            try: self._close_loop(*job)
            except Exception: traceback.print_exc()
            time.sleep(.25)

    # finishing ----------------------------------------------------------
    def due(self):
        """Time to fuse everything into one surface: asked for, or the phone has stopped and there is something new."""
        idle = self.arrive and time.time() - self.arrive[-1] > 3
        return len(self.kfs) >= 2 and (self.asked or self.wanted or (idle and len(self.kfs) - self.done_at >= min(3, len(self.kfs))))

    doing, detail, refused, apart = None, 2.4, None, 0.                             # apart: degrees between keyframes when every picture is looked at in turn; 0 is live

    def _measure(self, kfs, epoch):
        """"Best" quality: VGGT measures every keyframe again, five photos at a time. Waits whenever the phone is filming."""
        from . import depth
        if not depth.ready():
            self.doing = "get"; box = queue.Queue()

            def get():
                try: depth.fetch(box.put); box.put(None)
                except Exception as e: box.put(e)
            threading.Thread(target=get, daemon=True).start()
            while (f := box.get()) is not None:
                if isinstance(f, Exception): raise f
                yield f
        self.doing = "best"; todo = [k for k in kfs if k.id not in self.fine]; net = depth.Depth() if todo else None
        for i in range(0, len(todo), 5):
            while self.arrive and time.time() - self.arrive[-1] < 2 and epoch == self.epoch: time.sleep(.2)
            if epoch != self.epoch: return
            at = kfs.index(todo[i]); some = todo[i:i + 5]; some = some if len(some) == 5 else kfs[max(0, min(at, len(kfs) - 5)):][:5]
            w, h = depth.SIZE if some[0].wh[0] >= some[0].wh[1] else depth.SIZE[::-1]
            z, _ = net(np.stack([cv2.resize(cv2.imdecode(np.asarray(k.jpg), 1), (w, h), interpolation=cv2.INTER_AREA)[..., ::-1] for k in some]))
            for k, d in zip(some, z): self.fine[k.id] = d.astype(np.float32)
            yield min(1., (i + 5) / len(todo))

    def _spread(self, kfs, turn=7, move=.12):
        """Only the views that turned or moved enough since the one before."""
        out = [kfs[0]]
        for k in kfs[1:]:
            a, b = rigid(out[-1].M), rigid(k.M); d = float(np.median(k.pts[..., 2])) * scale_of(k.M)
            if angle(a[:3, :3].T @ b[:3, :3]) > turn or np.linalg.norm(a[:3, 3] - b[:3, 3]) > move * d: out.append(k)
        return out

    def _object(self, kfs, epoch):
        """Coma: a model of the object that is being scanned. Its views are lined up once more, together with the lens, on copies: the world stays as it is."""
        o, metre, was = self.coach.thing(), self.coach.metre, kfs; pts, air = np.zeros((0, 9), np.float32), np.zeros((0, 3), np.float32)
        try:
            if o and "p" in o:
                if not fuse.GPU: was = self._spread(kfs)             # a browser is slow: leave out views that hardly differ
                now = [copy.copy(k) for k in was]; steps = fuse.align(was, lens=True); M = None; p = np.array(o["p"]); r = o["r"]
                try:
                    while True: yield .3 * next(steps)
                except StopIteration as e: M = e.value
                if M is not None:
                    g = fuse.align.lens; s = float(np.median([scale_of(m) / scale_of(k.M) for m, k in zip(M, was)]))
                    for k, m in zip(now, M): k.M, k._w, k.f, k.pts = m, None, k.f * g, k.pts * np.array([1 / g, 1 / g, 1], np.float32)
                    lock = self.coach.lock; j = min(range(len(was)), key=lambda i: abs(was[i].id - lock["k"].id)) if lock else len(was) // 2
                    p = (M[j] @ np.linalg.inv(was[j].M) @ np.r_[p, 1.])[:3]; r *= s; metre = metre * s if metre else metre
                o = dict(o, p=[float(x) for x in p], r=float(r)); steps = fuse.solid(now, p.astype(np.float32), 2.6 * r)
                while True: yield .3 + .7 * next(steps)
        except StopIteration as e: pts, air = e.value
        finally: self.doing = None
        if len(pts) and all(k.q is None for k in kfs):          # no motion sensors: level it by the largest flat surface around it that faces the cameras
            mid = np.array(o["p"]); far = pts[np.linalg.norm(pts[:, :3] - mid, axis=1) > 1.3 * o["r"]]; up = np.mean([k.M[:3, 3] for k in kfs], 0) - mid; up /= np.linalg.norm(up)
            if len(far) > 300:
                N = far[:, 3:6]; try_ = N[np.random.default_rng(0).choice(len(N), 200)]; try_ = try_[try_ @ up > .3]
                if len(try_):
                    y = try_[((N @ try_.T) > .97).sum(0).argmax()]; near = (N @ y) > .94
                    if near.mean() > .3:
                        y = N[near].mean(0); y = y / np.linalg.norm(y); v = np.cross(y, [0, 1., 0]); s = np.linalg.norm(v); R = cv2.Rodrigues(v / max(s, 1e-9) * np.arctan2(s, y[1]))[0].astype(np.float32); c = mid.astype(np.float32)
                        pts = np.c_[(pts[:, :3] - c) @ R.T + c, pts[:, 3:6] @ R.T, pts[:, 6:9]].astype(np.float32); air = ((air - c) @ R.T + c).astype(np.float32)
            metre = 1.                                          # the phone's height says little without knowing where down is; the network was trained in metres
        if len(pts):                                            # leave the floor or table it stands on behind: the level surface that runs on past it
            r = o["r"]; q = pts[:, [0, 2]] - np.array(o["p"])[[0, 2]]; out = np.hypot(*q.T); m = (pts[:, 4] > .85) & (out > 1.15 * r) & (out < 1.8 * r) & (pts[:, 1] < o["p"][1] + .2 * r); y, x = pts[m, 1], np.c_[q[m], np.ones(m.sum())]
            if len(y) > 300:
                n, edge = np.histogram(y, 40); n = np.convolve(n, [1, 1, 1], "same"); i = int(n.argmax()); f = np.array([0, 0, (edge[i] + edge[i + 1]) / 2]); near = abs(y - f[2]) < .25 * r
                for _ in range(4):                              # its slope too, since a mapped floor is never quite level
                    if near.sum() < 200: break
                    f = np.linalg.lstsq(x[near], y[near], rcond=None)[0]; near = abs(y - x @ f) < .1 * r
                if near.sum() > .4 * len(y) and np.hypot(*f[:2]) < .3:
                    h = (pts[:, 1] - np.c_[q, np.ones(len(q))] @ f) / r; pts = pts[(h > .06) & ~((h < .25) & (pts[:, 4] > .6) & (out > .5 * r)) & ~((h < .5) & (pts[:, 4] > .6) & (out > 1.35 * r))]
        if epoch == self.epoch: self.emit("object", dict(points=pts, air=air, p=o.get("p") if o else None, r=o.get("r") if o else None, metre=metre))

    def finishing(self, detail=None, most=45000):
        detail = detail or self.detail
        with self.lock: kfs, epoch, best = [copy.copy(k) for k in self.kfs], self.epoch, self.best
        want, self.wanted = self.wanted, False
        if want: self.doing = "object"
        else: self.done_at, self.asked, self.doing = len(kfs), False, None
        if best and not want:
            try: yield from self._measure(kfs, epoch)
            except Exception:
                if epoch == self.epoch: self.best = False
                raise
            finally: self.doing = None
            if epoch != self.epoch: return
            for k in kfs:
                if k.id not in self.fine: continue
                h, w = k.pts.shape[:2]; z = cv2.resize(self.fine[k.id], (w, h), interpolation=cv2.INTER_LINEAR); m = k.ok_at(w, h) & (k.pts[..., 2] > 0)
                if m.sum() < 50: continue
                z = z * np.median(k.pts[..., 2][m] / z[m]); x, y = np.meshgrid((np.arange(w) + .5) * k.wh[0] / w - k.wh[0] / 2, (np.arange(h) + .5) * k.wh[1] / h - k.wh[1] / 2); k.pts = np.stack([x / k.f * z, y / k.f * z, z], -1).astype(np.float32)
        if want: yield from self._object(kfs, epoch); return
        closed = self.coach.sleepy; steps = fuse.room.snug(kfs, fuse.View) if closed and sum(k.q is not None for k in kfs) > .8 * len(kfs) else fuse.align(kfs); M = None
        try:
            while True: yield .3 * next(steps)
        except StopIteration as e: M = e.value
        if M is not None:
            with self.lock:
                if epoch != self.epoch: return
                after = M[-1] @ np.linalg.inv(self.kfs[len(kfs) - 1].M)      # whatever was mapped meanwhile comes along
                for i, k in enumerate(self.kfs): k.set_pose(M[i] if i < len(kfs) else after @ k.M)
                for i, k in enumerate(kfs): k.M, k._w = M[i], None
                self.path = [k.M[:3, 3].tolist() for k in self.kfs]; poses = [(k.id, k.M.copy()) for k in self.kfs]
            self.emit("poses", dict(poses=poses, path=list(self.path), loop=None))
        steps = fuse.finish(kfs, detail=detail, most=most, closed=closed)
        try:
            while True: yield .3 + .7 * next(steps)
        except StopIteration as e: skin, grid = e.value
        with self.lock:
            if epoch != self.epoch: return
            veil = [(k.id, np.packbits(grid.knows(k.world()), bitorder="little")) for k in kfs if len(k.shown)] if skin else []
            self.finished = dict(skin=skin, veil=veil, best=best, fill=grid.fill if skin else None, closed=skin and grid.closed)
        self.emit("finished", self.finished)

    def _close_loop(self, kf, fr, feat, f, epoch):
        if epoch != self.epoch or kf.id < 14 or kf.id - self.last_loop < 4 or kf.desc is None: return
        steps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(self.path[:kf.id + 1]), axis=0), axis=1))]
        view = float(np.median(kf.pts[..., 2])) * scale_of(kf.M)
        old = [k for k in self.kfs[:kf.id - 12] if np.linalg.norm(k.M[:3, 3] - kf.M[:3, 3]) < view + .2 * (steps[kf.id] - steps[k.id])
               and steps[kf.id] - steps[k.id] > 2 * view]
        for cand, _, rv, _ in self._similar(fr, old, 1, desc=(kf.kp, kf.desc), at=kf):
            S = self._sensed(cand, kf)
            if S is not None and angle(S.T @ cv2.Rodrigues(rv)[0].T) > 25: continue
            self.last_loop = kf.id                                 # win or lose, leave the GPU to the mapper for a while
            res = self._pair(cand, feat, f)
            if not self._fits(res, .7, .6, 1): continue
            g = kf.ok; s = float(np.median(res["pts"][..., 2][g] / np.maximum(kf.pts[..., 2][g], 1e-6)))
            target = cand.M @ np.linalg.inv(res["T"]) @ np.diag([s, s, s, 1.])
            # reject look-alike places: the phone's heading and the distance walked must allow it
            S = self._sensed(cand, kf); walked = np.linalg.norm(np.diff(np.array(self.path[cand.id:kf.id + 1]), axis=0), axis=1).sum()
            if S is not None and angle(S.T @ res["T"][:3, :3].T) > 20: continue
            if np.linalg.norm(target[:3, 3] - kf.M[:3, 3]) > .25 * walked: continue
            with self.lock:
                if epoch != self.epoch: return
                L = np.real(logm(target @ np.linalg.inv(kf.M)))
                chain = self.kfs[cand.id + 1:]
                for k in chain: k.set_pose(expm(min(1., (k.id - cand.id) / (kf.id - cand.id)) * L) @ k.M)
                self.path = [k.M[:3, 3].tolist() for k in self.kfs]
                self.loops += 1; self.last_loop = kf.id
                poses = [(k.id, k.M.copy()) for k in chain]
            self.emit("poses", dict(poses=poses, path=list(self.path), loop=[kf.id, cand.id]))
