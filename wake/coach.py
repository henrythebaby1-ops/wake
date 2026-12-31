"""Tells the person filming what is missing, where to point the phone and how fast to go.

- Pace: how fast the camera turns and moves, against what this computer can keep up with.
- Gaps: a floor plan of what has been filmed. Floor that ends without a wall or object is a gap.
- Things: which sides of the object in front have been filmed, like a 3D scanner that walks you around it.
- Blind spots: parts of the picture whose depth the network is not sure about (blank, shiny, dark).
"""
import base64
import time
from collections import deque

import cv2
import numpy as np

try:
    from .names import SKIP, Namer
    NAMES = Namer()
except ImportError: NAMES, SKIP = None, set()   # the website has no naming model

RING = 24                                   # directions around the phone
SIDES = 12                                  # sides of one object, for Coma
CELL = .2                                   # floor plan cell in metres


def turn_of(a, b): return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def side(az):
    """az: degrees to the right of where the phone points."""
    return "ahead" if abs(az) < 35 else "behind you" if abs(az) > 135 else "on your right" if az > 0 else "on your left"


class Coach:
    def __init__(self, engine): self.e = engine; self.coma = self.sleepy = False; self.clear()

    def clear(self):
        self.poses, self.spins = deque(maxlen=90), deque(maxlen=90); self.light = 128.; self.plan = None; self.gaps = []; self.ring = [0] * RING; self.at = 0.; self.count = -1; self.map = None; self.sent = self.edition = 0
        self.told, self.now, self.since, self.still, self.pace = {}, None, 0., time.time(), 0.; self.metre = self.level = None; self.up = False; self.quiet = 0.; self.held = []; self.lock, self.maybe, self.seen_at = None, None, None; self.full = 0.; self.known, self.target, self.aimed, self.rush, self.held_q, self.found = [], None, None, 0., None, 0.

    # ---------------------------------------------------------------- every video frame
    def frame(self, fr, pose=None):
        t = fr.time; self.light = .8 * self.light + .2 * float(fr.gray[::8, ::8].mean())
        q = fr.meta.get("q")
        if isinstance(q, list) and len(q) == 4:
            try:
                q = np.asarray(q, float); n = np.linalg.norm(q); x, y, z, w = q / n
                self.spins.append((t, np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])))
            except (TypeError, ValueError, ZeroDivisionError): pass
        if pose is not None: self.poses.append((t, pose)); self.held_q = self.spins[-1][1] if self.spins and self.spins[-1][0] == t else None

    def _speed(self):
        """Degrees and world units per second on purpose. A shaky hand goes back and forth, so the first and last thirds
        of the past second and a half are averaged before they are compared."""
        now = time.time(); turn = go = 0.
        for hist in (self.spins, self.poses):
            h = [p for p in list(hist) if now - p[0] < 1.5]
            if len(h) < 6 or h[-1][0] - h[0][0] < .5: continue
            k = len(h) // 3; a, b = h[:k], h[-k:]; dt = np.mean([p[0] for p in b]) - np.mean([p[0] for p in a])
            if dt < .2: continue
            f, g = (np.mean([p[1][:3, 2] for p in x], 0) for x in (a, b)); f, g = f / max(np.linalg.norm(f), 1e-9), g / max(np.linalg.norm(g), 1e-9)
            turn = max(turn, float(np.degrees(np.arccos(np.clip(f @ g, -1, 1)))) / dt)
            if hist is self.poses: go = float(np.linalg.norm(np.mean([p[1][:3, 3] for p in b], 0) - np.mean([p[1][:3, 3] for p in a], 0))) / dt
        return turn, go

    # ---------------------------------------------------------------- now and then
    def survey(self):
        """Redraw the floor plan and list the gaps in it. A few hundredths of a second."""
        e = self.e; now = time.time()
        if now - self.at < .7 or not self.poses: return
        with e.lock: kfs = list(e.kfs)
        if len(kfs) == self.count and now - self.at < 3: return
        self.at, self.count = now, len(kfs)
        if len(kfs) < 2: return
        c = self.poses[-1][1][:3, 3]; kfs = sorted(kfs, key=lambda k: np.linalg.norm(k.M[:3, 3] - c))[:150]; P = []
        for k in kfs:
            if getattr(k, "thin", None) is None:
                p = k.pts[4::9, 4::9]; k.pick = k.ok[4::9, 4::9] & (p[..., 2] < 4 * np.median(p[..., 2])); k.thin = p[k.pick]
            P.append(k.thin @ k.M[:3, :3].T.astype(np.float32) + k.M[:3, 3].astype(np.float32))
        P = np.concatenate(P); self.hue = np.concatenate([k.tint[k.pick] for k in kfs]); cams = np.array([k.M[:3, 3] for k in kfs]); eye = float(np.median(cams[:, 1])); typ = float(np.median(np.linalg.norm(P[::7] - c, axis=1)))
        if len(P) < 300: return
        d = P - c; r = np.linalg.norm(d, axis=1); az = np.arctan2(d[:, 0], -d[:, 2]); el = np.degrees(np.arcsin(np.clip(d[:, 1] / np.maximum(r, 1e-6), -1, 1))); b = np.floor(az / (2 * np.pi) * RING).astype(int) % RING
        self.ring = (np.bincount(b[abs(el) < 28], minlength=RING) > 12).astype(int).tolist()
        # floor: the height with the most surface, clearly below the phone
        y = P[:, 1]; low = y[(y < eye - .12 * typ) & (y > eye - 1.6 * typ)]; self.floor = None
        if len(low) > 200:
            n, edge = np.histogram(low, 60); n = np.convolve(n, [1, 1, 1], "same"); i = int(n.argmax())
            if n[i] > .04 * len(P): self.floor = float(np.median(low[abs(low - edge[i] - (edge[1] - edge[0]) / 2) < 1.6 * (edge[1] - edge[0])]))
        if self.floor is None:
            if self.level is None or not len(low) or (abs(P[r < 1.5 * typ, 1] - self.level) < .05 * typ).sum() < 60: self.gaps = []; self.metre = None; return
            self.floor = self.level
        self.level = self.floor
        self.metre = m = (eye - self.floor) / 1.45; g = CELL * m; pad = 6
        self.up = bool(((y > eye + .35 * m) & (y < eye + 3 * m) & (el > 25)).sum() > 40)           # there is a ceiling at all
        xz = P[:, [0, 2]]; near = np.abs(xz - c[[0, 2]]).max(1) < 30 * m; xz, h = xz[near], (y[near] - self.floor) / m
        lo = np.minimum(xz.min(0), c[[0, 2]]) - pad * g; W, H = (np.ceil((np.maximum(xz.max(0), c[[0, 2]]) - lo) / g).astype(int) + pad); ij = np.floor((xz - lo) / g).astype(int)
        def draw(m_): im = np.zeros((H, W), np.float32); np.add.at(im, (ij[m_, 1], ij[m_, 0]), 1.); return im
        ones = np.ones((3, 3), np.uint8); solid = cv2.morphologyEx((draw((h > .22) & (h < 1.9)) >= 2).astype(np.uint8), cv2.MORPH_CLOSE, ones); ground = cv2.morphologyEx((draw(abs(h) < .13) >= 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ground = cv2.morphologyEx(ground, cv2.MORPH_OPEN, ones); known = ground | cv2.dilate(solid, ones); rim = cv2.dilate(ground, ones) & (1 - known); _, room, size, _ = cv2.connectedComponentsWithStats(1 - known, connectivity=4)
        self.plan = (ground, solid, rim, lo, g); n, lab, st, mid = cv2.connectedComponentsWithStats(rim, connectivity=8); gaps = []
        for i in range(1, n):
            if st[i, 4] < 8: continue
            yy, xx = np.nonzero(lab == i); j = np.argmin((xx - mid[i, 0]) ** 2 + (yy - mid[i, 1]) ** 2); spot = lo + (np.array([xx[j], yy[j]]) + .5) * g; area = size[room[yy[j], xx[j]], 4] * CELL ** 2
            # what stands between the phone and the gap?
            line = np.linspace(c[[0, 2]], spot, 40)[4:-3]; q = np.floor((line - lo) / g).astype(int); hid = bool(solid[np.clip(q[:, 1], 0, H - 1), np.clip(q[:, 0], 0, W - 1)].any())
            gaps.append(dict(p=np.array([spot[0], self.floor, spot[1]]), hole=bool(area < 5), hid=hid, size=int(st[i, 4])))
        for q in gaps: q["since"] = min([o["since"] for o in self.held if np.hypot(*(o["p"] - q["p"])[[0, 2]]) < 1.2 * m], default=now)
        self.held = gaps; self.gaps = [q for q in gaps if now - q["since"] > 1.2]; self._draw(kfs, c, self.hue[near], h, ij, solid, ground, lo, g, W, H)

    def _aim(self, k):
        """The thing in the middle of the picture, if it stands out from what is behind it: where it is, how big, and where in the picture."""
        P = k.pts[4::9, 4::9]; ok = k.ok[4::9, 4::9]; z = np.where(ok, P[..., 2], 0); h, w = z.shape; mid = z[h * 2 // 5:h * 3 // 5 + 1, w * 2 // 5:w * 3 // 5 + 1]; mid = mid[mid > 0]
        if len(mid) < 4: return None
        d = float(np.percentile(mid, 30)); near = ((z > .7 * d) & (z < 1.28 * d)).astype(np.uint8); near[P[..., 1] > np.percentile(P[..., 1][ok], 97)] = 0
        _, lab, st, c = cv2.connectedComponentsWithStats(cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), connectivity=4); i = lab[h * 2 // 5:h * 3 // 5 + 1, w * 2 // 5:w * 3 // 5 + 1]; i = np.bincount(i.ravel(), minlength=len(st)); i[0] = 0; i = int(i.argmax())
        if not i: return None
        # its width in the upper part, since below it often runs into the floor
        x, y, bw, bh, area = st[i]; m = lab == i; row = m[y:y + max(2, int(bh * .7))]; cols = np.flatnonzero(row.sum(0) > .25 * len(row))
        if len(cols) < 3 or len(cols) > .72 * w or cols[0] == 0 and cols[-1] == w - 1 or area < 12: return None
        out = [z[y:y + len(row), q] for q in (max(0, cols[0] - 3), min(w - 1, cols[-1] + 3))]; back = [float(np.median(v[v > 0])) if (v > 0).any() else 9 * d for v in out]
        if min(back) < 1.28 * d: return None                                             # part of something bigger, such as a wall
        q = P[y:y + len(row), cols[0]:cols[-1] + 1][row[:, cols[0]:cols[-1] + 1]]; q = q[q[:, 2] > 0]; width = float(np.ptp(np.percentile(q[:, 0], [4, 96]))); mid = np.median(q, 0) + [0, 0, .4 * width]; s_ = float(np.cbrt(np.linalg.det(k.M[:3, :3])))
        return dict(p=k.M[:3, :3] @ mid + k.M[:3, 3], r=width * s_ / 2, wall=min(back) - d < 1.6 * width, box=(cols[0] / w, y / h, (cols[-1] + 1) / w, min(1., (y + bh) / h)))

    def _label(self, o, k):
        """Ask what the object is called, from its part of the picture."""
        if NAMES is None or o["tries"] > 5 or o["sure"] > .75 or NAMES.busy: return
        im = cv2.imdecode(np.asarray(k.jpg), 1); H, W = im.shape[:2]; a, b, c, d = o["box"]; x, y = (a + c) / 2 * W, (b + d) / 2 * H; s = max((c - a) * W, (d - b) * H) * .58
        x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((x - s, W), (x + s, W), (y - s, H), (y + s, H)))
        if min(x1 - x0, y1 - y0) < 80: return
        def tell(name, sure):
            o["tries"] += 1
            if sure > max(.45, o["sure"]): o["name"], o["sure"] = name, sure
        NAMES.ask(im[y0:y1, x0:x1].copy(), tell)

    def _around(self, now):
        """The next side to film of the object that the phone stays on."""
        e = self.e; k = e.ref
        if k is None or not self.poses: return None
        if k is not self.aimed:
            self.aimed = k; a = self._aim(k); o = None
            if a:
                o = next((o for o in self.known if np.linalg.norm(o["p"] - a["p"]) < 1.1 * max(o["r"], a["r"])), None)
                if o is None: o = dict(a, name="", sure=0., tries=0, since=now); self.known = self.known[-60:] + [o]
                else: o.update(p=.6 * o["p"] + .4 * a["p"], r=.6 * o["r"] + .4 * a["r"], wall=a["wall"], box=a["box"])
                self._label(o, k)
            elif self.target is not None and now - self.target["seen"] < 2.5: o = self.target       # a single unsure picture changes nothing
            if o is not self.target and o is not None: o["since"] = now
            self.target = o
            if a: o["seen"] = now
        o = self.target
        if o is None or now - o["since"] < 1.5 or o["name"] in SKIP: return None
        c = self.poses[-1][1][[0, 2], 3]; d = o["p"][[0, 2]] - c; far = float(np.linalg.norm(d)); d = d / max(far, 1e-9)
        with e.lock: eyes = np.array([[*q.M[[0, 2], 3], *q.M[[0, 2], 2]] for q in e.kfs])
        v = eyes[:, :2] - o["p"][[0, 2]]; r = np.linalg.norm(v, axis=1); see = (r > 1e-6) & (r < 2.2 * far) & (-(v * eyes[:, 2:]).sum(1) > .86 * r * np.linalg.norm(eyes[:, 2:], axis=1)); ang = lambda x: np.arctan2(x[..., 1], x[..., 0])
        if not see.any(): return None
        got = ang(v[see]); here = float(ang(-d)); wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi; open_ = []
        for t in np.radians((60, -60, 100, -100, 180)):                                      # side to side first, then the back
            if o["wall"] and abs(t) > np.pi / 2: continue
            if abs(wrap(got - here - t)).min() > np.radians(38): open_.append(float(t))
        o["got"], o["left"] = int(len(np.unique(np.floor(got / (np.pi / 4))))), open_
        if not open_ or o["got"] > 6: return None
        if o.get("said") and now - o["said"][1] > 25: o["said"] = None
        if not o.get("said"): o["said"] = [now, now]
        if now - o["said"][0] > 9: return None                                              # they chose to walk on
        o["said"][1] = now; t = open_[0]; x = np.array([np.cos(here + t), np.sin(here + t)]); q = o["p"][[0, 2]] + x * o["r"]; right = np.array([-d[1], d[0]])
        part = "back" if abs(t) > 3 else "right side" if x @ right > 0 else "left side"
        return ("side", f"Scan the {part} of {'the ' + o['name'] if o['name'] else 'this object'}"), np.array([q[0], o["p"][1], q[1]])

    # ---------------------------------------------------------------- Coma: one object, from every side
    def focus(self, on):
        self.coma = bool(on); self.sleepy &= not self.coma; self.lock = self.maybe = self.seen_at = None

    def _hold(self, now):
        """Settle on the object in the middle of the picture. It is remembered relative to a keyframe, so it moves along when the map is corrected."""
        k = self.e.ref
        if k is None or k is self.seen_at: return
        self.seen_at = k; a = self._aim(k)
        if self.lock is None:
            if a is None:                                             # it does not stand out, for instance on a table: take whatever is in the middle
                P, ok = k.pts[4::9, 4::9], k.ok[4::9, 4::9]; h, w = ok.shape; s = np.s_[h * 2 // 5:h * 3 // 5 + 1, w * 2 // 5:w * 3 // 5 + 1]; q = P[s][ok[s]]
                if len(q) < 4: return
                q = q[q[:, 2] <= np.percentile(q[:, 2], 50)]; r = .16 * float(np.median(q[:, 2])); m = np.median(q, 0) + [0, 0, r]; a = dict(p=k.M[:3, :3] @ m + k.M[:3, 3], r=r * float(np.cbrt(np.linalg.det(k.M[:3, :3]))), weak=True)
            b = self.maybe; self.maybe = dict(a, n=1)
            if b is not None and np.linalg.norm(a["p"] - b["p"]) < 1.6 * max(a["r"], b["r"]):
                self.maybe["n"] = b["n"] + 1; self.maybe.update(p=(a["p"] + b["p"]) / 2, r=(a["r"] + b["r"]) / 2)
                if self.maybe["n"] >= (3 if a.get("weak") else 2): self.lock = dict(k=k, q=np.linalg.inv(k.M) @ [*self.maybe["p"], 1.], r=self.maybe["r"], name="", sure=0., tries=0)
        elif a is not None:
            p = self._where()
            if np.linalg.norm(a["p"] - p) < 1.2 * max(a["r"], self.lock["r"]): self.lock.update(k=k, q=np.linalg.inv(k.M) @ [*(.8 * p + .2 * a["p"]), 1.], r=.8 * self.lock["r"] + .2 * a["r"]); self.lock["box"] = a["box"]; self._label(self.lock, k)

    def _where(self): return (self.lock["k"].M @ self.lock["q"])[:3]

    def thing(self):
        """What has been filmed of the object: a string of sides, where the phone stands, and whether it was seen from above."""
        if not self.coma: return None
        self._hold(time.time())
        if self.lock is None: return dict(sides="0" * SIDES, got=0, top=False, done=False)
        p, r = self._where(), self.lock["r"]
        with self.e.lock: M = np.array([k.M for k in self.e.kfs])
        got = np.zeros(SIDES, int); top = False; here = None
        if len(M):
            v = M[:, :3, 3] - p; d = np.linalg.norm(v, axis=1); look = M[:, :3, 2] / np.linalg.norm(M[:, :3, 2], axis=1)[:, None]; see = (d > 1e-6) & (d < 14 * r) & (-(v * look).sum(1) > .84 * d)
            flat = np.hypot(v[:, 0], v[:, 2]); high = np.degrees(np.arctan2(v[:, 1], flat)); a = np.floor(np.arctan2(v[:, 2], v[:, 0]) / (2 * np.pi) * SIDES).astype(int) % SIDES
            got[a[see & (high < 70)]] = 1; top = bool((see & (high > 38)).any())
        if self.poses: c = self.poses[-1][1][:3, 3] - p; here = round(float(np.arctan2(c[2], c[0]) / (2 * np.pi) * SIDES) % SIDES, 2)
        return dict(sides="".join(map(str, got)), got=int(got.sum()), top=top, done=bool(got.sum() >= SIDES - 1 and top), here=here, p=[round(float(x), 4) for x in p], r=round(float(r), 4), name=self.lock["name"])

    def _object(self, now):
        """What to do next to film the whole object."""
        self._hold(now)
        if self.lock is None: return ("aim", "Put the object in the middle and step sideways"), None
        o = self.thing(); p, r = np.array(o["p"]), o["r"]; M = self.poses[-1][1] if self.poses else None; it = "the " + o["name"] if o["name"] else "it"
        if M is None: return ("aim", "Hold the object in the middle"), p
        d = p - M[:3, 3]; far = float(np.linalg.norm(d))
        if d @ M[:3, 2] / max(far * np.linalg.norm(M[:3, 2]), 1e-9) < .84: return ("aim", f"Point back at {it if o['name'] else 'the object'}"), p
        if far > 9 * r: return ("near", "Go closer"), p
        if o["done"]: return ("done", "Got every side. Make the model on your computer"), None
        if o["got"] >= SIDES - 1: return ("top", f"Now film {it} from above"), p
        n = np.array([int(c) for c in o["sides"]]); step = [next((i for i in range(1, SIDES) if not n[int(o["here"] + s * i) % SIDES]), SIDES) for s in (1, -1)]
        t = 1 if step[0] <= step[1] else -1; a = (o["here"] + t) * 2 * np.pi / SIDES; x = np.array([np.cos(a), np.sin(a)]) * np.hypot(d[0], d[2]) + p[[0, 2]] - M[[0, 2], 3]; right = np.array([-d[2], d[0]])
        w = "right" if x @ right > 0 else "left"
        if min(step) > 1 and min(step) < SIDES // 2: return ("round", f"Keep walking to the {w}, looking at {it}"), None
        return ("round", f"Walk around {it} to the {w}"), None

    # ---------------------------------------------------------------- Sleepy: a whole room, from the middle
    def nod(self, on): self.sleepy = bool(on); self.coma &= not self.sleepy; self.full = 0.

    def room(self):
        """Which directions have been filmed: walls, floor and ceiling, each as a string of sides."""
        if not self.sleepy: return None
        with self.e.lock: K = [(k.M[:3, :3] / np.cbrt(np.linalg.det(k.M[:3, :3])), k.wh[0] / 2 / k.f, k.wh[1] / 2 / k.f) for k in self.e.kfs]
        out = {}; az = (np.arange(SIDES) + .5) * 2 * np.pi / SIDES
        for name, el in (("walls", 0), ("floor", -48), ("ceiling", 42)):
            c, s = np.cos(np.radians(el)), np.sin(np.radians(el)); d = np.stack([np.sin(az) * c, np.full(SIDES, s), -np.cos(az) * c], 1); got = np.zeros(SIDES, int)
            for R, w, h in K: q = d @ R; got |= (q[:, 2] > .05) & (abs(q[:, 0]) < .97 * w * q[:, 2]) & (abs(q[:, 1]) < .97 * h * q[:, 2])
            out[name] = "".join(map(str, got))
        n = {k: v.count("1") for k, v in out.items()}; done = n["walls"] >= SIDES - 1 and n["floor"] >= SIDES - 2 and n["ceiling"] >= SIDES - 2
        return dict(out, got=sum(n.values()), of=3 * SIDES, done=done, ready=bool(self.full))

    def _room(self, now):
        """What to do next to film the whole room. When everything is filmed, Wake puts it together by itself."""
        r = self.room()
        if r["done"]:
            if not self.full: self.full = now; self.e.asked = True
            return ("done", "Got the whole room. Putting it together"), None
        if not self.poses: return ("round", "Hold the phone level and turn slowly"), None
        M = self.poses[-1][1]; look = M[:3, 2] / np.linalg.norm(M[:3, 2]); here = np.arctan2(look[0], -look[2]) / (2 * np.pi) * SIDES; el = float(np.degrees(np.arcsin(np.clip(look[1], -1, 1))))
        for name, at, words in (("walls", 0, "wall"), ("floor", -48, "floor"), ("ceiling", 42, "ceiling")):
            open_ = [i for i, c in enumerate(r[name]) if c == "0"]
            if len(open_) <= (1 if name == "walls" else 2): continue
            off = [((i + .5 - here + SIDES / 2) % SIDES) - SIDES / 2 for i in open_]; j = int(np.argmin([abs(o) - (.8 if o > 0 else 0) for o in off])); o = off[j]; a = (open_[j] + .5) * 2 * np.pi / SIDES; c, s = np.cos(np.radians(at)), np.sin(np.radians(at))
            way = M[:3, 3] + np.array([np.sin(a) * c, s, -np.cos(a) * c]) * (self.metre or 1.)
            if at == 0 and el < -22: t = "Point up at the wall"
            elif at == 0 and el > 22: t = "Point down at the wall"
            elif at < 0 and el > -28: t = "Now the floor. Point down"
            elif at > 0 and el < 22: t = "Now the ceiling. Point up"
            elif abs(o) > 4: t = f"Turn all the way round. Some of the {words} is missing there"
            else: t = f"Turn slowly to the {'right' if o > 0 else 'left'}, with small steps"
            return ("round", t), way
        return ("round", "Keep turning slowly"), None

    def _draw(self, kfs, c, hue, h, ij, solid, ground, lo, g, W, H):
        """The scan from above in its own colours, for the corner of the phone's screen."""
        i = (h > -.3) & (h < 1.9); w = np.exp(2.5 * h[i])[:, None].astype(np.float32); im = np.zeros((H, W, 4), np.float32); np.add.at(im, (ij[i, 1], ij[i, 0]), np.concatenate([hue[i] * w, w], 1))
        near = cv2.GaussianBlur(im, (0, 0), .9); im = np.where(im[..., 3:] > 0, im, near); rgb = im[..., :3] / np.maximum(im[..., 3:], 1e-6)
        rgb = np.where(solid[..., None] > 0, rgb * .45 + 140, rgb * .8); known = ((ground | solid) > 0) * 255.
        R = 40; x, y = np.floor((c[[0, 2]] - lo) / g).astype(int); x0, y0 = max(0, x - R), max(0, y - R); cut = np.dstack([rgb[..., ::-1], known])[y0:y + R, x0:x + R].clip(0, 255).astype(np.uint8)
        path = [k.M[[0, 2], 3] for k in sorted(kfs, key=lambda k: k.id)]; near = lambda p: abs(p - c[[0, 2]]).max() < R * g; at = lambda p: [round(float(v), 1) for v in (p - lo) / g - [x0, y0]]; self.edition += 1
        self.map = dict(n=self.edition, png=base64.b64encode(cv2.imencode(".png", cut)[1]).decode(), w=cut.shape[1], h=cut.shape[0], org=[float(lo[0] + x0 * g), float(lo[1] + y0 * g)], cell=float(g),
                        path=[at(p) for p in path if near(p)], gaps=[at(q["p"][[0, 2]]) for q in self.gaps if near(q["p"][[0, 2]])])

    def _net(self, k, T, f, w, h):
        """A square net lying on the surface in the picture: corner positions, row by row, null where the depth is unknown."""
        H, W = k.ok.shape; n = 12 if w > h else 15; m = 15 if w > h else 11; y, x = np.meshgrid(np.linspace(3, H - 4, n).astype(int), np.linspace(3, W - 4, m).astype(int), indexing="ij")
        q = k.pts[y, x] @ T[:3, :3].T + T[:3, 3]; z = np.maximum(q[..., 2], 1e-3); u, v = q[..., 0] / z * f / w + .5, q[..., 1] / z * f / h + .5; ok = k.ok[y, x] & (q[..., 2] > .02) & (abs(u - .5) < .7) & (abs(v - .5) < .7)
        return dict(m=m, p=[[round(float(a), 3), round(float(b), 3), round(float(c), 2)] if o else 0 for a, b, c, o in zip(u.ravel(), v.ravel(), np.log(z).ravel(), ok.ravel())])

    def _blind(self, k, T, f, w, h):
        """Where in the current picture the last keyframe's depth is unsure."""
        ok = cv2.resize(k.ok.astype(np.float32), (6, 4) if w > h else (4, 6), interpolation=cv2.INTER_AREA); n = ok.shape; out = []
        for y, x in np.argwhere(ok < .3):
            q = T[:3, :3] @ np.array([((x + .5) / n[1] - .5) * w / f, ((y + .5) / n[0] - .5) * h / f, 1.])
            if q[2] > .1:
                u, v = q[0] / q[2] * f / w + .5, q[1] / q[2] * f / h + .5
                if 0 < u < 1 and 0 < v < 1: out.append([round(float(u), 3), round(float(v), 3)])
        return out, float((ok < .3).mean())

    # ---------------------------------------------------------------- what to say
    def advice(self):
        e = self.e; now = time.time(); turn, go = self._speed(); step = max(.35, float(np.median(e.times)) / 1e3 if e.times else .35)
        ref, fr = e.ref, e.latest; typ = float(np.median(ref.thin[:, 2])) * float(np.cbrt(np.linalg.det(ref.M[:3, :3]))) if ref is not None and getattr(ref, "thin", None) is not None and len(ref.thin) else None
        top = max(min(1.8 * self.metre if self.metre else 1e9, .6 * typ / step if typ else 1e9), .6 * self.metre if self.metre else 0); fast = turn / np.clip(24 / step, 32, 70), go / top; self.pace += (max(fast) - self.pace) * .25
        if self.pace < 1: self.rush = now
        if max(fast) > .12: self.still = now
        blind, share, net = [], 0., None
        if ref is not None and fr is not None and fr.ref is ref and fr.T is not None: blind, share = self._blind(ref, fr.T, ref.f, fr.gray.shape[1], fr.gray.shape[0]); net = self._net(ref, fr.T, ref.f, fr.gray.shape[1], fr.gray.shape[0])
        say = None; way = None
        if e.state != "lost": self.found = now
        if e.state == "lost" and now - self.found > .5: say = ("lost", "Stop. Point back"); way = self._back()
        elif self.light < 32: say = ("dark", "Too dark. Turn on a light")
        elif self.pace > 1 and now - self.rush > .6: say = ("fast", "Turn slower" if fast[0] >= fast[1] else "Walk slower")
        elif len(e.kfs) < 3: say = ("start", "Take a step sideways to begin")
        elif self.coma: say, way = self._object(now)
        elif self.sleepy: say, way = self._room(now)
        elif share > .55: say = ("blind", "I can’t read this. Show an edge or some detail")
        else:
            g = self._around(now) or self._gap(now)
            if g: say, way = g
            elif share > .2: say = ("spots", "I can’t read the marked parts. Try another angle")
            elif now - self.still > 5: say = ("slow", "Got this part. You can walk on")
            else: say = ("good", "Good pace. Keep going")
        # hold a message long enough to read, unless something urgent comes up
        if self.now is None or say[0] == self.now[0] or self.now[0] in ("lost", "dark") or now - self.since > 2.4 or say[0] in ("lost", "fast", "dark"):
            if self.now is None or say[0] != self.now[0]: self.since = now
            self.now = (*say, way)
        k, text, way = self.now; out = dict(kind=k, text=text, pace=round(float(min(self.pace, 2)), 2), blind=blind if k in ("spots", "blind") else [], left=self.missing(), coma=self.thing(), room=self.room())
        if self.poses:
            M = self.poses[-1][1]; out["net"] = net if e.state == "tracking" else None; out["at"] = [round(float(M[0, 3]), 3), round(float(M[2, 3]), 3)]
            if self.map and self.map["n"] != self.sent: out["map"] = self.map; self.sent = self.map["n"]
            out["ring"] = "".join(map(str, self.ring)); out["head"] = round(float(np.degrees(np.arctan2(M[0, 2], -M[2, 2]))), 1)
            if k == "lost":                                          # the camera is lost, but the motion sensors still know which way it turned
                if self.held_q is None or not self.spins: way = None
                else: M = M.copy(); M[:3, :3] = M[:3, :3] @ self.held_q.T @ self.spins[-1][1]
            if way is not None:
                d = M[:3, :3].T @ (way - M[:3, 3]); u = M[:3, :3].T @ np.array([0, 1., 0]); d = d / max(np.linalg.norm(d), 1e-9)
                out.update(dir=[round(float(v), 3) for v in (d[0], -d[1], -d[2])], up=[round(float(v), 3) for v in (u[0], -u[1], -u[2])])
        return out

    def _gap(self, now):
        """The most useful gap near the phone, each mentioned for a few seconds and then left alone for a while."""
        if not self.poses: return None
        M = self.poses[-1][1]; c = M[:3, 3]; look = M[:3, 2]; head = np.degrees(np.arctan2(look[0], -look[2])); tilt = float(np.degrees(np.arcsin(np.clip(look[1], -1, 1))))
        def fresh(key):
            a = next((v for k, v in self.told.items() if (k == key if isinstance(key, str) or isinstance(k, str) else np.hypot(k[0] - key[0], k[1] - key[1]) < 1.2)), None)
            if a is None: a = self.told[key] = [now, now]
            if now - a[1] > 30: a[0] = now
            if now - a[0] > 5: self.quiet = now + 5; return False              # said it; now let them walk
            a[1] = now; return True
        if self.metre is None:
            return (("down", "Tilt down so I can see the floor"), None) if len(self.e.kfs) >= 5 and tilt > -25 and fresh("floor") else None
        if now < self.quiet: return None
        m = self.metre; found = []
        for g in self.gaps:
            d = g["p"] - c; far = float(np.hypot(d[0], d[2])) / m; az = (np.degrees(np.arctan2(d[0], -d[2])) - head + 180) % 360 - 180
            if far > 3.5 or (abs(az) < 35 and not g["hole"] and not g["hid"]): continue             # what lies ahead comes by itself
            if far > 1.2 and abs(az) < 35 and not g["hid"]: continue                                 # already in the picture
            found.append((far + abs(az) / 90 - .06 * min(g["size"], 20), far, az, g))
        for _, far, az, g in sorted(found, key=lambda f: f[0]):
            if not fresh((g["p"][0] / m, g["p"][2] / m)): continue
            w = side(az)
            if g["hid"]: s = "I can’t see behind this. Step around it" if w == "ahead" else f"Something is hidden {w}. Look behind it"
            elif g["hole"]: s = "Stop. Point down, the floor here is missing" if far < 1.3 else f"Point {w.replace('on your ', '').replace('behind you', 'back')}. Some floor is missing there"
            else: s = "Stop. Point back, I can’t see behind you" if w == "behind you" else f"Point {'right' if az > 0 else 'left'}. I can’t see that side yet"
            return ("gap", s), g["p"]
        return None

    def _back(self):
        """Lost: the last spot that worked, so the arrow can point at it."""
        r = self.e.ref; return None if r is None else r.M[:3, 3] + r.M[:3, 2] * (float(np.median(r.pts[..., 2][r.ok])) if r.ok.any() else 1.)

    def missing(self):
        """For the end of the walk: how many places are still open."""
        return dict(floor=sum(g["hole"] and not g["hid"] for g in self.gaps), hidden=sum(g["hid"] and g["hole"] for g in self.gaps), sides=sum(not g["hole"] for g in self.gaps))
