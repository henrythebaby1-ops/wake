"""Finish a world: fuse the depth of every keyframe into one surface and lay the photos on it.

1. All depth maps are averaged in a sparse grid of signed distances. Free space seen by one view erases
   strays left by another, and small gaps close by themselves.
2. The zero level becomes a triangle mesh (surface nets).
3. Every piece of surface takes its picture from one well-placed photo, in patches as large as possible.
   Small colour offsets per vertex make neighbouring photos meet without a visible step.
"""
import cv2
import numpy as np

try:
    import mlx.core as mx
    GPU = hasattr(mx, "take")
except ImportError: GPU = False

N = 8                                       # voxels along a block
LOCAL = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.int32)
BIAS = 1 << 20


def key(b): return ((b[..., 0].astype(np.int64) + BIAS) << 42) | ((b[..., 1].astype(np.int64) + BIAS) << 21) | (b[..., 2].astype(np.int64) + BIAS)


def unkey(k): return np.stack([(k >> 42) - BIAS, ((k >> 21) & (2 * BIAS - 1)) - BIAS, (k & (2 * BIAS - 1)) - BIAS], -1).astype(np.int32)


class View:
    """One keyframe: depth in world units, camera pose and photo."""

    def __init__(self, k, depth=None):
        z = k.pts[..., 2] if depth is None else depth
        self.id, self.s = k.id, float(np.cbrt(np.linalg.det(k.M[:3, :3]))); self.h, self.w = z.shape
        ok = k.ok if k.ok.shape == z.shape else cv2.resize(k.ok.astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0
        self.z = np.where(ok, z * self.s, 0).astype(np.float32); self.R, self.c = k.M[:3, :3] / self.s, k.M[:3, 3]
        self.f = k.f * self.w / k.wh[0]; self.k = k
        zz = np.where(self.z > 0, self.z, np.nan); gx, gy = np.gradient(zz, axis=1), np.gradient(zz, axis=0)
        slope = np.hypot(gx, gy) * self.f / np.maximum(self.z, 1e-6); self.face = np.nan_to_num(1 / np.sqrt(1 + slope ** 2)).astype(np.float32)

    def local(self, p): return (p - self.c.astype(np.float32)) @ self.R.astype(np.float32)

    def pixels(self, q): d = np.maximum(q[..., 2], 1e-6); return q[..., 0] / d * self.f + self.w / 2, q[..., 1] / d * self.f + self.h / 2


class Grid:
    def __init__(self, views, detail=2.4, most=45000):
        near = np.concatenate([v.z[::6, ::6][v.z[::6, ::6] > 0] for v in views]); self.typical = float(np.median(near)); self.far = 3.2 * self.typical
        self.v = detail * self.typical / float(np.median([v.f for v in views]))
        while True:                                                 # a coarser grid for very large places
            self.trunc = 4 * self.v; keys = []
            for v in views:
                y, x = np.nonzero((v.z > 0) & (v.z < self.far)); y, x = y[::5], x[::5]; z = v.z[y, x]
                ray = np.stack([(x + .5 - v.w / 2) / v.f, (y + .5 - v.h / 2) / v.f, np.ones(len(x))], -1).astype(np.float32)
                for d in (-self.trunc, 0, self.trunc): keys.append(np.unique(key(np.floor((ray * (z + d)[:, None] @ v.R.T.astype(np.float32) + v.c.astype(np.float32)) / (self.v * N)).astype(np.int32))))
            self.keys = np.unique(np.concatenate(keys))
            if len(self.keys) <= most: break
            self.v *= max(1.12, (len(self.keys) / most) ** .5)
        self.blocks = unkey(self.keys); self.d = np.zeros((len(self.keys), N ** 3), np.float32); self.wt = np.zeros_like(self.d)

    def find(self, b):
        """Index of each block, or -1."""
        k = key(b); i = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1); return np.where(self.keys[i] == k, i, -1)

    def add(self, v):
        size = self.v * N; q = v.local((self.blocks + .5) * size); x, y = v.pixels(q); m = size * .9 / np.maximum(q[:, 2], 1e-3) * v.f
        i = np.flatnonzero((q[:, 2] > size * .2) & (q[:, 2] < self.far + self.trunc) & (x > -m) & (y > -m) & (x < v.w + m) & (y < v.h + m))
        for i in np.array_split(i, max(1, len(i) // 6000)):
            if len(i): (self._gpu if GPU else self._cpu)(v, i)

    def _cpu(self, v, i):
        q = v.local(((self.blocks[i][:, None] * N + LOCAL + .5) * self.v).astype(np.float32)); x, y = v.pixels(q); xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        ok = (q[..., 2] > 1e-3) & (xi >= 0) & (yi >= 0) & (xi < v.w) & (yi < v.h); j = np.where(ok, np.clip(yi, 0, v.h - 1) * v.w + np.clip(xi, 0, v.w - 1), 0)
        z = v.z.ravel()[j]; e = (z - q[..., 2]) / self.trunc; ok &= (z > 0) & (z < self.far) & (e > -1)
        w = np.where(ok, v.face.ravel()[j] ** 2 * (self.typical / np.maximum(z, self.typical * .25)) ** 2 + 1e-3, 0); w = np.where(e > 1, w * .25, w)
        a = self.wt[i]; t = a + w; self.d[i] = np.where(t > 0, (self.d[i] * a + np.clip(e, -1, 1) * w) / np.maximum(t, 1e-9), 0); self.wt[i] = np.minimum(t, 60)

    def _gpu(self, v, i):
        A = mx.array; o = A(((self.blocks[i] * N + .5) * self.v - v.c).astype(np.float32))[:, None]; q = (o + A((LOCAL * self.v).astype(np.float32))) @ A(v.R.astype(np.float32))
        zq = q[..., 2]; dz = mx.maximum(zq, 1e-6); xi = mx.floor(q[..., 0] / dz * v.f + v.w / 2).astype(mx.int32); yi = mx.floor(q[..., 1] / dz * v.f + v.h / 2).astype(mx.int32)
        ok = (zq > 1e-3) & (xi >= 0) & (yi >= 0) & (xi < v.w) & (yi < v.h); j = mx.where(ok, yi * v.w + xi, 0)
        z = mx.take(A(v.z.ravel()), j); e = (z - zq) / self.trunc; ok = ok & (z > 0) & (z < self.far) & (e > -1)
        w = mx.where(ok, mx.take(A(v.face.ravel()), j) ** 2 * (self.typical / mx.maximum(z, self.typical * .25)) ** 2 + 1e-3, 0.); w = mx.where(e > 1, w * .25, w)
        a = A(self.wt[i]); t = a + w; d = mx.where(t > 0, (A(self.d[i]) * a + mx.clip(e, -1, 1) * w) / mx.maximum(t, 1e-9), 0.); t = mx.minimum(t, 60.); mx.eval(d, t); self.d[i] = np.array(d); self.wt[i] = np.array(t)

    def padded(self, a, lo, hi, fill):
        """Blocks with a border taken from their neighbours."""
        n = N + lo + hi; out = np.full((len(a), n, n, n), fill, a.dtype); a = a.reshape(-1, N, N, N); r = [(-1, slice(0, lo), slice(N - lo, N)), (0, slice(lo, lo + N), slice(0, N)), (1, slice(lo + N, n), slice(0, hi))]
        r = [t for t in r if t[1].stop > t[1].start]
        for dx, ox, ix in r:
            for dy, oy, iy in r:
                for dz, oz, iz in r:
                    j = self.find(self.blocks + np.array([dx, dy, dz], np.int32)); m = j >= 0; out[m, ox, oy, oz] = a[j[m], ix, iy, iz]
        return out

    def close(self, rounds=4):
        """Let known distances spread into unknown voxels, which closes pinholes."""
        known = self.wt > .02
        for _ in range(rounds):
            d, k = self.padded(np.where(known, self.d, 0), 1, 1, 0.), self.padded(known.astype(np.float32), 1, 1, 0.)
            c = (slice(None),) + (slice(1, -1),) * 3; sd = np.zeros((len(d), N, N, N), np.float32); sk = np.zeros_like(sd)
            for ax in (1, 2, 3):
                for o in (slice(0, -2), slice(2, None)): s = list(c); s[ax] = o; sd += d[tuple(s)]; sk += k[tuple(s)]
            new = (sk.reshape(known.shape) >= 2) & ~known; self.d[new] = (sd / np.maximum(sk, 1)).reshape(known.shape)[new]; known |= new
        self.known = known

    def knows(self, p):
        """Points lying where the grid has seen surface or empty space."""
        q = np.floor(p / self.v).astype(np.int32); j = self.find(q >> 3); l = q & 7; return (j >= 0) & self.known[j, (l[:, 0] * N + l[:, 1]) * N + l[:, 2]]

    def mesh(self):
        """Surface nets: one vertex per cell the surface passes through."""
        d, k = self.padded(self.d, 0, 1, 1.), self.padded(self.known, 0, 1, False); c = lambda a, o: a[:, o[0]:N + o[0], o[1]:N + o[1], o[2]:N + o[2]]
        O = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]; all_, neg = np.ones((len(d), N, N, N), bool), np.zeros((len(d), N, N, N), np.int8)
        for o in O: all_ &= c(k, o); neg += c(d, o) < 0
        cell = all_ & (neg > 0) & (neg < 8); b, x, y, z = np.nonzero(cell); at = np.stack([x, y, z], -1)
        val = np.stack([d[b, x + o[0], y + o[1], z + o[2]] for o in O], 1); pos = np.zeros((len(b), 3), np.float32); cnt = np.zeros(len(b), np.float32)
        for i, p in enumerate(O):
            for ax in range(3):
                if p[ax]: continue
                q = list(p); q[ax] = 1; j = O.index(tuple(q)); a, e = val[:, i], val[:, j]; m = (a < 0) != (e < 0); t = np.where(m, a / np.where(m, a - e, 1), 0)
                for x_ in range(3): pos[:, x_] += np.where(m, p[x_] + (t if x_ == ax else 0), 0)
                cnt += m
        V = ((self.blocks[b] * N + at + .5 + pos / cnt[:, None]) * self.v).astype(np.float32)
        ids = np.full((len(d), N ** 3), -1, np.int32); ids[b, (x * N + y) * N + z] = np.arange(len(b))
        F = []
        for ax in range(3):
            o = [0, 0, 0]; o[ax] = 1; a, e = c(d, (0, 0, 0)), c(d, o); m = c(k, (0, 0, 0)) & c(k, o) & ((a < 0) != (e < 0)); b, x, y, z = np.nonzero(m); g = self.blocks[b] * N + np.stack([x, y, z], -1); flip = a[b, x, y, z] < 0
            u, w = (ax + 1) % 3, (ax + 2) % 3; quad = []
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                h = g.copy(); h[:, u] -= du; h[:, w] -= dw; j = self.find(h >> 3); l = h & 7; quad.append(np.where(j >= 0, ids[j, (l[:, 0] * N + l[:, 1]) * N + l[:, 2]], -1))
            q = np.stack(quad, 1); g = (q >= 0).all(1); q, flip = q[g], flip[g]; q[flip] = q[flip][:, ::-1]
            q = q[:, ::-1]; F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        return V, np.concatenate(F).astype(np.int32)


def exp7(x):
    """Small move, turn and scale of the world as a 4x4 matrix."""
    M = np.eye(4); M[:3, :3] = np.exp(x[6]) * cv2.Rodrigues(x[3:6].astype(np.float64))[0]; M[:3, 3] = x[:3]; return M


def align(kfs, rounds=12):
    """Move all keyframes together so that every feature lands where the other views saw it (as in MASt3R-SLAM's global
    optimisation: reprojection and depth, over neighbours and revisited places). A generator; returns the new matrices."""
    sift = cv2.SIFT_create(1400, contrastThreshold=.02); n = len(kfs); feats = []
    for i, k in enumerate(kfs):
        g = cv2.cvtColor(cv2.resize(cv2.imdecode(np.asarray(k.jpg), 1), k.wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); kp, d = sift.detectAndCompute(g, None); h, w = k.pts.shape[:2]
        if d is None: feats.append(None); continue
        p = np.array([q.pt for q in kp], np.float32); ix = np.clip(((p + .5) * [w / k.wh[0], h / k.wh[1]]).astype(int), 0, [w - 1, h - 1]); ok = k.ok[ix[:, 1], ix[:, 0]] if k.ok.shape == (h, w) else np.ones(len(p), bool)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6); feats.append((p[ok], np.sqrt(np.abs(d[ok]) / np.maximum(np.abs(d[ok]).sum(1, keepdims=True), 1e-6)).astype(np.float32), k.pts[ix[ok, 1], ix[ok, 0]].astype(np.float64)))
        if i % 8 == 0: yield .3 * i / n
    M = [k.M.astype(np.float64).copy() for k in kfs]; c = np.array([m[:3, 3] for m in M]); look = np.array([m[:3, 2] / np.linalg.norm(m[:3, 2]) for m in M]); reach = np.array([np.median(k.pts[..., 2]) * np.cbrt(np.linalg.det(k.M[:3, :3])) for k in kfs])
    pairs = {(i, j) for i in range(n) for j in (i + 1, i + 2, i + 3, i + 5) if j < n}
    for i in range(n):                                              # places seen again
        d = np.linalg.norm(c - c[i], axis=1) + reach[i] * .8 * (1 - look @ look[i]); d[max(0, i - 5):i + 6] = 1e9
        pairs |= {(min(i, j), max(i, j)) for j in np.argsort(d)[:5] if d[j] < 1.1 * reach[i]}
    links = []
    for t, (i, j) in enumerate(sorted(pairs)):
        if t % 25 == 0: yield .3 + .5 * t / len(pairs)
        if feats[i] is None or feats[j] is None or min(len(feats[i][0]), len(feats[j][0])) < 20: continue
        (pi, di, xi), (pj, dj, xj) = feats[i], feats[j]; S = di @ dj.T; a = S.argmax(1); b = S.argmax(0); top = S[np.arange(len(S)), a]; S[np.arange(len(S)), a] = -1; m = (b[a] == np.arange(len(a))) & (np.sqrt(np.maximum(2 - 2 * top, 0)) < .85 * np.sqrt(np.maximum(2 - 2 * S.max(1), 0)))
        i_, j_ = np.flatnonzero(m), a[m]
        if len(i_) < 16: continue
        K = np.array([[kfs[j].f, 0, kfs[j].wh[0] / 2], [0, kfs[j].f, kfs[j].wh[1] / 2], [0, 0, 1]]); ok, rv, tv, inl = cv2.solvePnPRansac(xi[i_], pj[j_].astype(np.float64), K, None, iterationsCount=200, reprojectionError=5., flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < max(14, .3 * len(i_)): continue
        # the place must also agree with where the walk says we are
        R = cv2.Rodrigues(rv)[0]; now = np.linalg.inv(M[j]) @ M[i]; now = now[:3, :3] / np.cbrt(np.linalg.det(now[:3, :3]))
        if np.degrees(np.arccos(np.clip((np.trace(R @ now.T) - 1) / 2, -1, 1))) > (12 if j - i < 6 else 18): continue
        e = inl.ravel()[:160]; links += [(i, j, xi[i_[e]], pj[j_[e]], xj[j_[e], 2]), (j, i, xj[j_[e]], pi[i_[e]], xi[i_[e], 2])]
    if len(links) < n: return None
    I = np.concatenate([np.full(len(l[2]), l[0]) for l in links]); J = np.concatenate([np.full(len(l[2]), l[1]) for l in links]); X = np.concatenate([l[2] for l in links]); px = np.concatenate([l[3] for l in links]).astype(np.float64); zz = np.concatenate([l[4] for l in links])
    L = np.concatenate([np.full(len(l[2]), t) for t, l in enumerate(links)]); li, lj = np.array([l[0] for l in links]), np.array([l[1] for l in links]); foc = np.array([k.f for k in kfs])[J]; mid = np.array([k.wh for k in kfs])[J] / 2; M = np.stack(M); size = float(np.median(reach)); first = None
    for it in range(rounds):
        yield .8 + .2 * it / rounds
        P = np.einsum("nab,nb->na", M[I][:, :3, :3], X) + M[I][:, :3, 3]; inv = np.linalg.inv(M); A = inv[J][:, :3, :3]; q = np.einsum("nab,nb->na", A, P) + inv[J][:, :3, 3]; z = np.maximum(q[:, 2], 1e-3)
        e = np.stack([(q[:, 0] / z * foc + mid[:, 0] - px[:, 0]) / 1.5, (q[:, 1] / z * foc + mid[:, 1] - px[:, 1]) / 1.5, np.log(z / np.maximum(zz, 1e-3)) / .04], 1); w = 1 / (1 + (e ** 2).sum(1) / 9); w[q[:, 2] < 1e-2] = 0; cost = np.log1p((e ** 2).sum(1) / 9).mean(); first = first or cost
        D = np.zeros((len(X), 3, 3)); D[:, 0, 0] = D[:, 1, 1] = foc / z / 1.5; D[:, 0, 2] = -q[:, 0] / z ** 2 * foc / 1.5; D[:, 1, 2] = -q[:, 1] / z ** 2 * foc / 1.5; D[:, 2, 2] = 1 / z / .04; D = D @ A
        G = np.zeros((len(X), 3, 7)); G[:, 0, 0] = G[:, 1, 1] = G[:, 2, 2] = 1; G[:, 0, 4], G[:, 0, 5], G[:, 1, 3], G[:, 1, 5], G[:, 2, 3], G[:, 2, 4] = P[:, 2], -P[:, 1], -P[:, 2], P[:, 0], P[:, 1], -P[:, 0]; G[:, :, 6] = P; Jc = D @ G; Jw = Jc * w[:, None, None]
        B = np.stack([np.bincount(L, (Jw[:, :, a] * Jc[:, :, b]).sum(1), len(links)) for a in range(7) for b in range(7)], 1).reshape(-1, 7, 7); g = np.stack([np.bincount(L, (Jw[:, :, a] * e).sum(1), len(links)) for a in range(7)], 1)
        H = np.zeros((n, 7, n, 7)); r = np.zeros((n, 7)); np.add.at(H, (li, slice(None), li), B); np.add.at(H, (lj, slice(None), lj), B); np.add.at(H, (li, slice(None), lj), -B); np.add.at(H, (lj, slice(None), li), -B); np.add.at(r, li, g); np.add.at(r, lj, -g)
        H = H.reshape(7 * n, 7 * n); H[np.arange(7 * n), np.arange(7 * n)] += 1e-3 * np.diag(H) + 1e-6; H[np.arange(7), np.arange(7)] += 1e12
        x = np.clip(-np.linalg.solve(H, r.ravel()).reshape(n, 7), -.3 * size, .3 * size); M = np.stack([exp7(x[i]) @ M[i] for i in range(n)])
        if abs(x).max() < 1e-5 * size: break
    moved = np.linalg.norm(M[:, :3, 3] - c, axis=1).max(); align.note = f"{len(links) // 2} links, cost {first:.3f} -> {cost:.3f}, moved up to {moved / size:.2f}"
    return M if cost < first and moved < 3 * size else None


def edges(F, n):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).astype(np.int64); k = np.unique(np.minimum(e[:, 0], e[:, 1]) * n + np.maximum(e[:, 0], e[:, 1])); a, b = k // n, k % n
    return np.r_[a, b], np.r_[b, a]


def tidy(V, F, small):
    """Drop loose bits, then smooth without shrinking."""
    n = len(V); a, b = edges(F, n); lab = np.arange(n)
    for _ in range(200):
        new = lab.copy(); np.minimum.at(new, a, lab[b]); new = new[new]; new = new[new]
        if (new == lab).all(): break
        lab = new
    size = np.bincount(lab[F[:, 0]], minlength=n); F = F[size[lab[F[:, 0]]] > small]; used = np.zeros(n, bool); used[F] = True; to = np.cumsum(used) - 1; V, F = V[used], to[F].astype(np.int32)
    n = len(V); a, b = edges(F, n); deg = np.maximum(np.bincount(a, minlength=n), 1)[:, None]
    for i in range(8): V = V + (.55 if i % 2 == 0 else -.57) * (np.stack([np.bincount(a, V[b, x], n) for x in range(3)], 1) / deg - V)
    return V.astype(np.float32), F, a, b, deg[:, 0]


def finish(kfs, depths=None, detail=2.4, most=45000):
    """A generator: yields progress, returns ([(keyframe id, points in its camera frame, colour offsets, triangles)], grid)."""
    views = [View(k, depths.get(k.id) if depths else None) for k in kfs]; views = [v for v in views if (v.z > 0).any()]
    g = Grid(views, detail, most)
    for i, v in enumerate(views): g.add(v); yield .45 * (i + 1) / len(views)
    g.close(); V, F = g.mesh(); yield .55
    if len(F) < 100: return [], g
    V, F, a, b, deg = tidy(V, F, 150); n = len(V); yield .65
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); nv = np.stack([np.bincount(F.ravel(), np.repeat(nrm[:, x], 3), n) for x in range(3)], 1); nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)
    # which photos see each vertex, and how well
    K = 6; cand, score = np.full((n, K), -1, np.int32), np.zeros((n, K), np.float32); tone, tsum = np.zeros((n, K, 3), np.float32), np.zeros((n, 3), np.float32); tw = np.zeros(n, np.float32)
    for i, v in enumerate(views):
        q = v.local(V); x, y = v.pixels(q); m = np.flatnonzero((q[:, 2] > .02 * g.typical) & (x > 3) & (y > 3) & (x < v.w - 3) & (y < v.h - 3) & (q[:, 2] < g.far * 1.3)); xi, yi, z = x[m].astype(int), y[m].astype(int), q[m, 2]
        d = v.z[yi, xi]; to = v.c - V[m]; dist = np.linalg.norm(to, axis=1); cos = (nv[m] * to).sum(1) / np.maximum(dist, 1e-9)
        o = (d > 0) & (abs(d - z) < .05 * z + 1.5 * g.v) & (cos > .12); m, xi, yi, z, cos = m[o], xi[o], yi[o], z[o], cos[o]
        im = cv2.GaussianBlur(cv2.resize(cv2.imdecode(np.asarray(v.k.jpg), 1), (v.w, v.h), interpolation=cv2.INTER_AREA), (0, 0), 5)[yi, xi, ::-1].astype(np.float32) * v.k.gain
        edge = np.minimum(np.minimum(xi, v.w - xi) / v.w, np.minimum(yi, v.h - yi) / v.h); s = (cos ** 1.5 / np.maximum(z / g.typical, .35) ** 2 * np.clip(edge * 12, .1, 1)).astype(np.float32)
        tsum[m] += im * s[:, None]; tw[m] += s; low = score[m].argmin(1); better = s > score[m, low]; m, low = m[better], low[better]; cand[m, low], score[m, low], tone[m, low] = i, s[better], im[better]
        yield .65 + .2 * (i + 1) / len(views)
    # large patches: every vertex prefers what its neighbours chose
    seen = score > 0; rel = score / np.maximum(score.max(1, keepdims=True), 1e-9); lab = np.where(seen.any(1), cand[np.arange(n), score.argmax(1)], -1)
    for r in range(24):
        sup = np.stack([np.bincount(a, (cand[a, j] == lab[b]) & (lab[b] >= 0), n) for j in range(K)], 1) / deg[:, None]; tot = np.where(seen, rel + min(2.5, .4 + .15 * r) * sup, -1); new = np.where(seen.any(1), cand[np.arange(n), tot.argmax(1)], -1)
        if r > 8 and (new == lab).mean() > .9995: break
        lab = new; yield .85 + .07 * r / 24
    yield .92
    for _ in range(4):                                             # corners no photo is sure of borrow from next to them
        m = (lab[a] < 0) & (lab[b] >= 0)
        if not m.any(): break
        got = np.full(n, -1); got[a[m]] = lab[b[m]]; lab = np.where(lab < 0, got, lab)
    # joins: blur "which photo" a little and let each photo end where another one outweighs it, a smooth line across triangles
    P, near = len(views), np.zeros(n, bool); near[a[lab[a] != lab[b]]] = True
    for _ in range(4): near[a[near[b]]] = True
    near &= lab >= 0; e = near[a] & (lab[b] >= 0); ea, eb = a[e], b[e]; at = np.flatnonzero(lab >= 0); pk, pw = at * P + lab[at], np.ones(len(at)); order = np.argsort(ea, kind="stable"); ea, eb = ea[order], eb[order]
    fixed = ~near[at]; still = pk[fixed]
    for _ in range(4):
        # weight of every (vertex, photo) = mean over the vertex and its neighbours
        first = np.searchsorted(pk, np.arange(n) * P); cnt = np.searchsorted(pk, (np.arange(n) + 1) * P) - first; c = cnt[eb]; src = np.repeat(first[eb] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())
        own = near[pk // P]; k = np.r_[np.repeat(ea, c) * P + pk[src] % P, pk[own]]; w = np.r_[pw[src], pw[own] * 2]; u, inv = np.unique(k, return_inverse=True); w = np.bincount(inv, w); tot = np.bincount(u // P, w, n); k, w = np.r_[u, still], np.r_[w / tot[u // P], np.ones(len(still))]; o = np.argsort(k); pk, pw = k[o], w[o]
    v_, l_ = pk // P, pk % P; o = np.lexsort((-pw, v_)); v_, l_, pw_ = v_[o], l_[o], pw[o]; head = np.r_[True, v_[1:] != v_[:-1]]; top, lab2, second = np.zeros(n), np.full(n, -1), np.zeros(n); top[v_[head]] = pw_[head]; lab2[v_[head]] = l_[head]; nxt = np.r_[False, head[:-1]] & ~head; second[v_[nxt]] = pw_[nxt]
    mean = tsum / np.maximum(tw, 1e-9)[:, None]; out = []; FL = lab2[F]
    for i, v in enumerate(views):
        t = np.flatnonzero((FL == i).any(1))
        if not len(t): continue
        q = v.local(V[F[t]]); x, y = v.pixels(q); t = t[((q[..., 2] > .02 * g.typical) & (x > -v.w * .02) & (y > -v.h * .02) & (x < v.w * 1.02) & (y < v.h * 1.02)).all(1)]
        if not len(t): continue
        u, inv = np.unique(F[t], return_inverse=True); hit = cand[u] == i; own = (tone[u] * hit[..., None]).sum(1); diff = np.where(hit.any(1)[:, None], np.clip(mean[u] - own, -110, 110), 0)
        j = np.minimum(np.searchsorted(pk, u * P + i), len(pk) - 1); mine = np.where(pk[j] == u * P + i, pw[j], 0); lead = np.where(lab2[u] == i, mine - second[u], mine - top[u])
        out.append((v.id, (v.local(V[u]) / v.s).astype(np.float32), np.c_[np.round(diff), np.round(np.clip(lead, -1, 1) * 127)].astype(np.int8), inv.reshape(-1, 3).astype(np.uint32)))
    yield 1.; return out, g
