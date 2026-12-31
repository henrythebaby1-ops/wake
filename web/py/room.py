"""Sleepy: close a scanned room. Finds the floor, the ceiling and straight walls around where the phone stood, and adds the parts of them that no
picture showed, so the scan becomes one closed room. What was filmed always stays; nothing is put in front of something the camera saw through.

World: +y is up. Everything here is plain numpy and OpenCV, so it runs in a browser too."""
import copy

import cv2
import numpy as np


def _peak(y, first, share=.25):
    """The lowest (first=0) or highest (first=-1) height that much level surface lies at."""
    n, e = np.histogram(y, 160); n = np.convolve(n, [1, 1, 1], "same"); i = np.flatnonzero(n > share * n.max())[first]; w = e[1] - e[0]
    return float(np.median(y[abs(y - e[i] - w / 2) < 1.5 * w]))


def _flow(vals, seen):
    """Known cells keep their values; they run softly into the unknown ones."""
    m = seen.astype(np.float32); near = [(vals * m[..., None], m)]
    while min(near[-1][1].shape) > 2: a, b = near[-1]; near.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    a, b = near[-1]; out = np.where(b[..., None] > 1e-6, a / np.maximum(b, 1e-6)[..., None], (vals * m[..., None]).sum((0, 1)) / max(m.sum(), 1))
    for a, b in near[-2::-1]:
        big = cv2.resize(out.astype(np.float32), b.shape[::-1], interpolation=cv2.INTER_LINEAR).reshape(*b.shape, -1); w = np.clip(b * 1.5, 0, 1)[..., None]; out = big * (1 - w) + a / np.maximum(b, 1e-6)[..., None] * w
    return cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.2)


def outline(mask, short):
    """A room's shape as straight walls that meet at right angles: [x0, y0, x1, y1, ...], where wall j lies at c[j] and runs from c[j-1] to c[j+1]."""
    big = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); p = max(cs, key=cv2.contourArea)[:, 0]
    p = np.floor((p + 1) / 2.); d = np.abs(np.roll(p, -1, 0) - p).sum(1) > 0; p = p[d]                 # corners of cells, in cells
    c = []; q = []                                                                                   # walk along it, one straight piece at a time
    for a in p:
        if q and a[0] != q[-1][0] and a[1] != q[-1][1]: q.append(np.array([a[0], q[-1][1]]))          # a diagonal step becomes a corner
        q.append(a)
    q = [a for i, a in enumerate(q) if (a != q[i - 1]).any()]; n = len(q); keep = []
    for i in range(n):
        a, b, e = q[i - 1], q[i], q[(i + 1) % n]
        if (a[0] == b[0]) != (b[0] == e[0]): keep.append(b)
    if len(keep) < 4: return None
    k = np.array(keep); c = [(k[i][0] if k[i][0] == k[(i + 1) % len(k)][0] else k[i][1]) for i in range(len(k))]
    if k[0][0] != k[1][0]: c = c[1:] + c[:1]                                                         # start with a wall of constant x
    if len(c) % 2: return None
    c = [float(v) for v in c]
    while len(c) > 4:                                                                                # drop the shortest pieces, joining their neighbours
        m = len(c); L = [abs(c[(j + 1) % m] - c[j - 1]) for j in range(m)]; j = int(np.argmin(L))
        if L[j] >= short: break
        a, b = (j - 1) % m, (j + 1) % m; la, lb = L[a], L[b]; v = (c[a] * la + c[b] * lb) / max(la + lb, 1e-9); c[a] = v; c = [x for i, x in enumerate(c) if i not in (j, b)] if b else [v if i == a else x for i, x in enumerate(c) if i not in (j, b)]
        if b == 0: c = c[-1:] + c[:-1] if (len(c) and j % 2 == 1) else c
    return c


def plan(V, nv, views, typical):
    """Floor, ceiling and straight walls of the room the cameras stand in, or None."""
    up, down = nv[:, 1] > .93, nv[:, 1] < -.93; cams = np.array([v.c for v in views]); eye = float(np.median(cams[:, 1])); low = up & (V[:, 1] < eye - .2 * typical)
    if low.sum() < 400: return None
    floor = _peak(V[low, 1], 0); m = (eye - floor) / 1.45; high = down & (V[:, 1] > eye + .25 * m) & (V[:, 1] < eye + 4 * m); side = abs(nv[:, 1]) < .25
    if high.sum() > 300: top = _peak(V[high, 1], -1, .4)
    else: y = V[side & (V[:, 1] > floor + 1.2 * m), 1]; top = max(floor + 2.3 * m, float(np.percentile(y, 97)) if len(y) > 300 else 0)
    # turn the plan so that the walls run along its axes
    a = np.arctan2(nv[side, 2], nv[side, 0]); hist = np.bincount((np.floor(np.degrees(a) * 2) % 180).astype(int), minlength=180).astype(float); hist = cv2.GaussianBlur(np.tile(hist, 3)[None], (0, 0), 3)[0, 180:360]; t = np.radians((hist.argmax() + .5) / 2)
    near = abs((a - t + np.pi / 4) % (np.pi / 2) - np.pi / 4) < np.radians(6)
    if near.sum() > 50: t += float(np.median((a[near] - t + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    Q = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); flat = lambda p: p[..., [0, 2]] @ Q.T; s = .05 * m; P2 = flat(V); C2 = flat(cams)
    # free space on the plan: wherever the camera looked through
    ends = []
    for v in views:
        z = v.z[6::12, 6::12]; y, x = np.nonzero((z > 0) & (z < 4 * typical)); z = z[y, x]; r = np.stack([(x * 12 + 6.5 - v.w / 2) / v.f * z, (y * 12 + 6.5 - v.h / 2) / v.f * z, z], -1); ends.append(flat(r @ v.R.T + v.c))
    al = np.concatenate([*ends, C2]); lo = np.percentile(al, .3, axis=0) - 1.0 * m; hi = np.percentile(al, 99.7, axis=0) + 1.0 * m; lo, hi = np.minimum(lo, C2.min(0) - m), np.maximum(hi, C2.max(0) + m); W, H = np.ceil((hi - lo) / s).astype(int) + 1
    if W * H > 4e6: return None
    free = np.zeros((H, W), np.uint16); cell = lambda p: np.floor((p - lo) / s * 16).astype(np.int32)
    for v, e in zip(views, ends):
        one = np.zeros((H, W), np.uint8); c = tuple(int(q) for q in cell(flat(v.c)))
        for q in cell(e): cv2.line(one, c, (int(q[0]), int(q[1])), 1, 1, cv2.LINE_8, 4)
        free += cv2.morphologyEx(one, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    box = lambda r: np.ones((2 * int(round(r / s)) + 1,) * 2, np.uint8); room = (free >= min(2, len(views))).astype(np.uint8); room = cv2.morphologyEx(cv2.copyMakeBorder(room, 20, 20, 20, 20, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, box(.4 * m))[20:-20, 20:-20]; room = cv2.morphologyEx(room, cv2.MORPH_OPEN, box(.25 * m))
    n, lab = cv2.connectedComponents(room, connectivity=4); ci = np.clip(np.floor((C2 - lo) / s).astype(int), 0, [W - 1, H - 1]); own = np.bincount(lab[ci[:, 1], ci[:, 0]], minlength=n); own[0] = 0
    if not own.any(): return None
    c = outline((lab == own.argmax()).astype(np.uint8), .45 * m / s)
    if c is None: return None
    c = [lo[j % 2] + x * s for j, x in enumerate(c)]; k = len(c); N2 = nv[:, [0, 2]] @ Q.T; tall = side & (V[:, 1] > floor + .15 * m); area = np.array([[c[j], c[(j + 1) % k]] if j % 2 == 0 else [c[(j + 1) % k], c[j]] for j in range(k)])      # corner between wall j and j+1
    for j in range(k):                                              # each wall goes where its surface was measured
        ax = j % 2; a, b = sorted((c[j - 1], c[(j + 1) % k])); w = tall & (abs(N2[:, ax]) > .9) & (P2[:, 1 - ax] > a) & (P2[:, 1 - ax] < b) & (abs(P2[:, ax] - c[j]) < .4 * m)
        if w.sum() > 150:
            h, e = np.histogram(P2[w, ax], 40); h = np.convolve(h, [1, 1, 1], "same"); i = int(h.argmax()); d = e[1] - e[0]; c[j] = float(np.median(P2[w, ax][abs(P2[w, ax] - e[i] - d / 2) < 1.5 * d]))
    corner = np.array([[c[j], c[(j + 1) % k]] if j % 2 == 0 else [c[(j + 1) % k], c[j]] for j in range(k)]); shape = np.zeros((H, W), np.uint8); cv2.fillPoly(shape, [np.round((corner - lo) / s * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return dict(floor=floor, top=top, metre=m, Q=Q, c=c, corner=corner, shape=shape, lo=lo, s=s, side=side, mid=C2.mean(0), ceiling=bool(high.sum() > 300))


def level(kfs, M, view, rounds=4):
    """Pictures of the same place must agree on how far away it is. The turn between them is known, so only each picture's size is solved for, all together."""
    n = len(kfs); M = [m.copy() for m in M]; x0 = np.zeros(n)
    for _ in range(rounds):
        vs = []
        for k, m in zip(kfs, M): k = copy.copy(k); k.M = m; vs.append(view(k))
        look = np.array([v.R[:, 2] for v in vs]); P = []
        for v in vs:
            z = v.z[4::8, 4::8]; y, x = np.nonzero(z > 0); z = z[y, x]; P.append((np.stack([(x * 8 + 4.5 - v.w / 2) / v.f * z, (y * 8 + 4.5 - v.h / 2) / v.f * z, z], -1) @ v.R.T + v.c).astype(np.float32))
        I, J, D, W = [], [], [], []
        for i in range(n):
            for j in np.flatnonzero(look @ look[i] > .72):
                if i == j or len(P[i]) < 40: continue
                q = vs[j].local(P[i]); a, b = vs[j].pixels(q); ok = (q[:, 2] > .05) & (a > 2) & (b > 2) & (a < vs[j].w - 3) & (b < vs[j].h - 3); z = vs[j].z[b[ok].astype(int), a[ok].astype(int)]; g = z > 0
                if g.sum() < 40: continue
                e = np.log(z[g] / q[ok, 2][g]); m = np.median(e); s = np.median(abs(e - m)); I.append(i); J.append(j); D.append(m); W.append(np.sqrt(min(g.sum(), 400)) / 20 / (s + .03))
        if len(I) < n: break
        I, J, D, W = map(np.array, (I, J, D, W)); x = np.zeros(n)
        for _ in range(8):
            r = x[I] - x[J] - D; w = W ** 2 / (1 + (r / .06) ** 2); H = np.zeros((n, n)); np.add.at(H, (I, I), w); np.add.at(H, (J, J), w); np.add.at(H, (I, J), -w); np.add.at(H, (J, I), -w); b = np.bincount(I, w * D, n) - np.bincount(J, w * D, n); H[np.arange(n), np.arange(n)] += 6; x = np.linalg.solve(H, b - 6 * x0)
        x -= np.median(x); x0 = x0 + x
        for m, s in zip(M, x): m[:3, :3] *= np.exp(s)
        if abs(x).max() < .005: break
    level.note = f"sizes {np.std(x0):.3f}"; return M


def mesh(kfs, M, rounds=10, hold=(.12, .012, .12), tie=.02):
    """Lay the surfaces of all overlapping pictures onto each other at once: each picture may shift, turn and grow a little (hold: metres, radians, size)
    from where the motion sensors put it."""
    n = len(kfs); M = [m.copy() for m in M]; start = [m.copy() for m in M]; size = lambda m: np.cbrt(np.linalg.det(m[:3, :3])); G = []
    for k in kfs:
        p = cv2.GaussianBlur(k.pts, (0, 0), 1.5); q = np.cross(cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3), cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)); q *= np.where((q * p).sum(-1, keepdims=True) > 0, -1, 1); q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
        h, w = p.shape[:2]; ok = k.ok_at(w, h) & ((q * p).sum(-1) < -.25 * p[..., 2]); s = max(1, round(w / 34)); g = np.zeros((h, w), bool); g[s // 2::s, s // 2::s] = True; g &= ok; G.append((k.pts[g].astype(np.float64), k.pts, q, ok, k.f * w / k.wh[0], w, h))
    for it in range(rounds):
        c = np.array([m[:3, 3] for m in M]); look = np.array([m[:3, 2] / size(m) for m in M]); H, r, off = np.zeros((n, n, 7, 7)), np.zeros((n, 7)), []; reach = (.4, .35, .3, .25, .2, .15, .12, .1, .1, .1)[min(it, 9)]
        for i in range(n):
            P = G[i][0]
            if len(P) < 20: continue
            a = P @ M[i][:3, :3].T + c[i]
            for j in np.flatnonzero(look @ look[i] > .64):
                if i == j: continue
                _, pts, nrm, ok, f, w, h = G[j]; s = size(M[j]); R = M[j][:3, :3]; q = (a - c[j]) @ R / s ** 2; z = np.maximum(q[:, 2], 1e-6); x, y = q[:, 0] / z * f + w / 2, q[:, 1] / z * f + h / 2; g = np.flatnonzero((q[:, 2] > .05) & (x > 1) & (y > 1) & (x < w - 2) & (y < h - 2))
                if len(g) < 25: continue
                xi, yi = x[g].astype(int), y[g].astype(int); m = ok[yi, xi]; g, xi, yi = g[m], xi[m], yi[m]
                b = pts[yi, xi] @ R.T + c[j]; v = nrm[yi, xi] @ R.T / s; e = ((a[g] - b) * v).sum(1); m = np.linalg.norm(a[g] - b, axis=1) < reach * 2; m &= abs(e) < reach
                if m.sum() < 20: continue
                e, v, u, t = e[m], v[m], a[g][m] - c[i], b[m] - c[j]; wt = 1 / (1 + (e / .05) ** 2) * min(len(e), 200) / len(e) / tie ** 2 / 200
                A = np.c_[v, np.cross(u, v), (u * v).sum(1)]; B = -np.c_[v, np.cross(t, v), (t * v).sum(1)]; Aw, Bw = A * wt[:, None], B * wt[:, None]; H[i, i] += Aw.T @ A; H[j, j] += Bw.T @ B; H[i, j] += Aw.T @ B; H[j, i] += Bw.T @ A; r[i] += Aw.T @ e; r[j] += Bw.T @ e; off.append(np.median(abs(e)))
        if not off: return M
        w = np.array([hold[0], hold[0] / 3, hold[0], hold[1], hold[1], hold[1], hold[2]]) ** -2.
        for i in range(n): far = np.r_[c[i] - start[i][:3, 3], cv2.Rodrigues((M[i][:3, :3] / size(M[i])) @ (start[i][:3, :3] / size(start[i])).T)[0].ravel(), np.log(size(M[i]) / size(start[i]))]; H[i, i] += np.diag(w); r[i] += w * far
        H[:, :, 6, 6] += 1e4                                         # everything smaller always fits better, so the sizes may only change against each other
        x = np.clip(-np.linalg.solve(H.transpose(0, 2, 1, 3).reshape(7 * n, 7 * n), r.ravel()).reshape(n, 7), -.15, .15)
        for i in range(n): M[i][:3, :3] = np.exp(x[i, 6]) * cv2.Rodrigues(x[i, 3:6])[0] @ M[i][:3, :3]; M[i][:3, 3] += x[i, :3]
        mesh.note = f"surfaces {100 * np.median(off):.1f} cm apart"
        if abs(x).max() < .002: break
    return M


def snug(kfs, view):
    """Someone who turns on the spot hardly moves, so sizes drift: settle them from the overlaps, then lay the surfaces onto each other.
    A generator, like fuse.align; returns the new matrices."""
    yield 0.
    M = level(kfs, [k.M.astype(np.float64) for k in kfs], view); yield .3
    M = mesh(kfs, M); yield .5
    from . import fuse
    better = yield from fuse.align(kfs, start=M, hold=(.1, .008, .1, 300))      # surfaces cannot tell when a picture slides along a wall; its details can
    if better is not None: M = mesh(kfs, better, hold=(.05, .005, .05))
    snug.note = level.note + ", " + getattr(mesh, "note", "no overlaps"); yield 1.
    return M


def shell(V, nv, tint, views, typical, step):
    """(points, colours, triangles) that close the room, or None when there is no room to be found."""
    r = plan(V, nv, views, typical)
    if r is None: return None
    floor, top, m, Q, c, corner, shape, lo, s, side = (r[x] for x in ("floor", "top", "metre", "Q", "c", "corner", "shape", "lo", "s", "side")); k = len(c); H, W = shape.shape
    grey = np.median(tint[side], 0) if side.any() else np.full(3, 170.); parts = []

    def sheet(o, ex, ey, inside, face, slack, plain):
        """One flat piece: o + x*ex + y*ey, x and y in cells of s, facing the room along `face`. Adds the cells of `inside` that no surface covers."""
        h, w = inside.shape; d = V - o; x, y, z = d @ ex / s, d @ ey / s, d @ face; on = (abs(z) < slack) & (x >= 0) & (y >= 0) & (x < w) & (y < h); g = y[on].astype(int) * w + x[on].astype(int); cnt = np.bincount(g, minlength=w * h); seen = cnt.reshape(h, w) > 0
        cover = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); gap = inside & (1 - cover)
        # leave out what a camera saw through, such as an open door
        yy, xx = np.nonzero(gap); p = (o + (xx + .5)[:, None] * s * ex + (yy + .5)[:, None] * s * ey).astype(np.float32); past, hit = np.zeros(len(p), int), np.zeros(len(p), int)
        for v in views:
            q = v.local(p); a, b = v.pixels(q); ok = np.flatnonzero((q[:, 2] > .05 * m) & (a > 2) & (b > 2) & (a < v.w - 3) & (b < v.h - 3)); f = v.z[b[ok].astype(int), a[ok].astype(int)]; past[ok] += f > q[ok, 2] + .35 * m + .08 * q[ok, 2]; hit[ok] += (f > 0) & (abs(f - q[ok, 2]) < .2 * m)
        bad = (past >= 2) & (past > 1.5 * hit); hole = np.zeros((h, w), np.uint8); hole[yy[bad], xx[bad]] = 1; hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); gap = gap & (1 - hole)
        gap = cv2.dilate(gap, np.ones((3, 3), np.uint8)) & inside & (1 - hole)
        if gap.sum() < 4: return
        good = seen & (cnt.reshape(h, w) > 0); mean = lambda q: (np.bincount(g, q, w * h) / np.maximum(cnt, 1)).reshape(h, w); vals = np.stack([mean(z[on]), *(mean(tint[on, i]) for i in range(3))], -1).astype(np.float32)
        out = _flow(vals, good) if good.sum() > 20 else np.broadcast_to(np.r_[0, plain].astype(np.float32), (h, w, 4))
        yy, xx = np.nonzero(gap); at = np.full((h + 1, w + 1), -1, np.int64); on_ = np.zeros((h + 1, w + 1), bool)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)): on_[yy + dy, xx + dx] = True
        vy, vx = np.nonzero(on_); at[vy, vx] = np.arange(len(vy)); u = out[np.minimum(vy, h - 1), np.minimum(vx, w - 1)]; pts = o + vx[:, None] * s * ex + vy[:, None] * s * ey + (np.clip(u[:, :1], -slack, slack) - .4 * step) * face
        a, b, c_, d_ = at[yy, xx], at[yy, xx + 1], at[yy + 1, xx], at[yy + 1, xx + 1]; tri = np.r_[np.c_[a, c_, b], np.c_[b, c_, d_]]
        if np.cross(ey, ex) @ face < 0: tri = tri[:, ::-1]
        parts.append((pts.astype(np.float32), np.clip(u[:, 1:], 0, 255).astype(np.uint8), tri.astype(np.uint32)))

    X, Y = np.array([Q[0, 0], 0, Q[0, 1]]), np.array([Q[1, 0], 0, Q[1, 1]]); U = np.array([0, 1., 0]); at = lambda x, y, h: x * X + y * Y + h * U; pale = np.clip(grey * .5 + 115, 0, 245)
    sheet(at(*lo, floor), X, Y, shape, U, .12 * m, grey * .6); sheet(at(*lo, top), X, Y, shape, -U, .15 * m, pale); tallness = int(np.ceil((top - floor) / s))
    for j in range(k):
        p, q = corner[j - 1], corner[j]; L = float(np.linalg.norm(q - p))
        if L < s: continue
        d = (q - p) / L; e = d[0] * X + d[1] * Y; n2 = np.array([-d[1], d[0]]); probe = (p + q) / 2 + n2 * 2.5 * s; i = np.clip(np.floor((probe - lo) / s).astype(int), 0, [W - 1, H - 1])
        if not shape[i[1], i[0]]: n2 = -n2
        sheet(at(*p, floor), e, U, np.ones((tallness, max(1, int(np.ceil(L / s)))), np.uint8), n2[0] * X + n2[1] * Y, .2 * m, grey)
    shell.found = dict(walls=k, height=round((top - floor) / m, 2), corner=((corner @ Q)).tolist(), floor=floor, top=top, metre=m, ceiling=r["ceiling"])
    if not parts: return None
    n = np.r_[0, np.cumsum([len(p[0]) for p in parts])]; return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] + int(o) for p, o in zip(parts, n)]).astype(np.uint32)
