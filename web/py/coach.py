"""Tells the person filming what is missing, where to point the phone and how fast to go.

- Pace: how fast the camera turns and moves, against what this computer can keep up with.
- Gaps: a floor plan of what has been filmed. Floor that ends without a wall or object is a gap.
- Blind spots: parts of the picture whose depth the network is not sure about (blank, shiny, dark).
"""
import base64
import time
from collections import deque

import cv2
import numpy as np

RING = 24                                   # directions around the phone
CELL = .2                                   # floor plan cell in metres


def turn_of(a, b): return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def side(az):
    """az: degrees to the right of where the phone points."""
    return "ahead" if abs(az) < 35 else "behind you" if abs(az) > 135 else "on your right" if az > 0 else "on your left"


class Coach:
    def __init__(self, engine): self.e = engine; self.clear()

    def clear(self):
        self.poses, self.spins = deque(maxlen=60), deque(maxlen=60); self.light = 128.; self.plan = None; self.gaps = []; self.ring = [0] * RING; self.at = 0.; self.count = -1; self.map = None; self.sent = self.edition = 0
        self.told, self.now, self.since, self.still, self.pace = {}, None, 0., time.time(), 0.; self.metre = self.level = None; self.up = False; self.quiet = 0.; self.held = []

    # ---------------------------------------------------------------- every video frame
    def frame(self, fr, pose=None):
        t = fr.time; self.light = .8 * self.light + .2 * float(fr.gray[::8, ::8].mean())
        q = fr.meta.get("q")
        if isinstance(q, list) and len(q) == 4:
            try:
                q = np.asarray(q, float); n = np.linalg.norm(q); x, y, z, w = q / n
                self.spins.append((t, np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])))
            except (TypeError, ValueError, ZeroDivisionError): pass
        if pose is not None: self.poses.append((t, pose))

    def _speed(self):
        """Degrees and world units per second over the last half second."""
        now = time.time(); turn = go = 0.
        for hist in (self.spins, self.poses):
            h = [p for p in list(hist) if now - p[0] < .7]
            if len(h) > 2 and h[-1][0] - h[0][0] > .2:
                dt = h[-1][0] - h[0][0]; turn = max(turn, turn_of(h[0][1][:3, :3], h[-1][1][:3, :3]) / dt)
                if hist is self.poses: go = float(np.linalg.norm(h[-1][1][:3, 3] - h[0][1][:3, 3])) / dt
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
        top = min(1.5 * self.metre if self.metre else 1e9, .45 * typ / step if typ else 1e9); fast = turn / np.clip(17 / step, 18, 48), go / top; self.pace += (max(fast) - self.pace) * .4
        if max(fast) > .12: self.still = now
        blind, share, net = [], 0., None
        if ref is not None and fr is not None and fr.ref is ref and fr.T is not None: blind, share = self._blind(ref, fr.T, ref.f, fr.gray.shape[1], fr.gray.shape[0]); net = self._net(ref, fr.T, ref.f, fr.gray.shape[1], fr.gray.shape[0])
        say = None; way = None
        if e.state == "lost": say = ("lost", "Stop. Point back at something you filmed")
        elif self.light < 32: say = ("dark", "Too dark. Turn on a light")
        elif self.pace > 1: say = ("fast", "Turn slower" if fast[0] >= fast[1] else "Walk slower")
        elif len(e.kfs) < 3: say = ("start", "Take a step sideways to begin")
        elif share > .55: say = ("blind", "I can’t read this. Show an edge or some detail")
        else:
            g = self._gap(now)
            if g: say, way = g
            elif share > .2: say = ("spots", "I can’t read the marked parts. Try another angle")
            elif now - self.still > 5: say = ("slow", "Got this part. You can walk on")
            elif .12 < self.pace < .3 and self.metre and turn < 8: say = ("quick", "You can go a little faster")
            else: say = ("good", "Good pace. Keep going")
        # hold a message long enough to read, unless something urgent comes up
        if self.now is None or say[0] == self.now[0] or self.now[0] in ("lost", "dark") or now - self.since > 2.4 or say[0] in ("lost", "fast", "dark"):
            if self.now is None or say[0] != self.now[0]: self.since = now
            self.now = (*say, way)
        k, text, way = self.now; out = dict(kind=k, text=text, pace=round(float(min(self.pace, 2)), 2), blind=blind if k in ("spots", "blind") else [], left=self.missing())
        if self.poses:
            M = self.poses[-1][1]; out["net"] = net if e.state == "tracking" else None; out["at"] = [round(float(M[0, 3]), 3), round(float(M[2, 3]), 3)]
            if self.map and self.map["n"] != self.sent: out["map"] = self.map; self.sent = self.map["n"]
            out["ring"] = "".join(map(str, self.ring)); out["head"] = round(float(np.degrees(np.arctan2(M[0, 2], -M[2, 2]))), 1)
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
            elif g["hole"]: s = "Point down. The floor here is missing" if far < 1.3 else f"Some floor is missing {w}"
            else: s = "Turn around. Behind you isn’t filmed yet" if w == "behind you" else f"Look {'right' if az > 0 else 'left'}. That side isn’t filmed yet"
            return ("gap", s), g["p"]
        return None

    def missing(self):
        """For the end of the walk: how many places are still open."""
        return dict(floor=sum(g["hole"] and not g["hid"] for g in self.gaps), hidden=sum(g["hid"] and g["hole"] for g in self.gaps), sides=sum(not g["hole"] for g in self.gaps))
