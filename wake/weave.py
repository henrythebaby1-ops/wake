"""Carry the texture around a gap on across it.

Each gap is laid flat together with the surface around it, painted from the photos there, and then completed with small
pieces of that same picture: first coarse, so boards and tiles line up, then finer, so the grain is real and not a blur.
"""
import time

import cv2
import numpy as np


def _grid(r, gap=1): return np.stack(np.meshgrid(np.arange(-r, r + 1, gap), np.arange(-r, r + 1, gap), indexing="ij"), -1).reshape(-1, 2)


def _patches(I, y, x, o):
    h, w = I.shape[:2]; return I[np.clip(y[:, None] + o[:, 0], 0, h - 1), np.clip(x[:, None] + o[:, 1], 0, w - 1)].reshape(len(y), -1)


def soften(I, m, s):
    """Blur that only listens to known pixels, and reaches everywhere. Wide blurs are made on a small copy."""
    h, w = m.shape; f = max(1, int(s / 2)); m = m.astype(np.float32); A = np.dstack([I * m[..., None], m]).astype(np.float32); s /= f
    if f > 1: A = cv2.resize(A, (-(-w // f), -(-h // f)), interpolation=cv2.INTER_AREA)
    out, have = np.zeros_like(A[..., :3]), np.zeros(A.shape[:2], np.float32)
    for k in range(9):
        B = cv2.GaussianBlur(A, (0, 0), s); c, t = B[..., :3] / np.maximum(B[..., 3:], 1e-6), np.clip(B[..., 3] * 8, 0, 1)
        if c.shape != out.shape: c, t = cv2.resize(c, out.shape[1::-1]), cv2.resize(t, out.shape[1::-1])
        t = t * (1 - have); out += c * t[..., None]; have += t
        if have.min() > .999 or min(A.shape[:2]) < 3: break
        A = cv2.resize(A, ((A.shape[1] + 1) // 2, (A.shape[0] + 1) // 2), interpolation=cv2.INTER_AREA)
    # what is still out of reach takes the overall colour
    c = (I * m[..., None]).reshape(-1, 3).sum(0) / max(float(m.sum()), 1e-6); out = out + c.astype(np.float32) * (1 - np.clip(have, 0, 1))[..., None]
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR) if f > 1 else out


def weave(I, known, hole, seed=0):
    """Fill hole (H, W bool) in a float picture from its known pixels. Returns the picture, or None if there is too little to copy."""
    rng = np.random.default_rng(seed); I = I.astype(np.float32); known = known & ~hole; pyr = [(I * known[..., None], known, hole)]
    while min(pyr[-1][1].shape) >= 40 and len(pyr) < 6 and cv2.distanceTransform(pyr[-1][2].astype(np.uint8), cv2.DIST_L2, 3).max() > 3.5:
        a, k, t = pyr[-1]; h, w = (k.shape[0] + 1) // 2, (k.shape[1] + 1) // 2; f = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA); c = f(k.astype(np.float32)); pyr.append((f(a) / np.maximum(c, 1e-6)[..., None] * (c > .5)[..., None], (c > .5) & ~(f(t.astype(np.float32)) > .5), f(t.astype(np.float32)) > .5))
    src = None
    for lv in range(len(pyr) - 1, -1, -1):
        a, k, t = pyr[lv]; h, w = k.shape; r = 3; inner = cv2.erode(np.pad(k, 1).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))[1:-1, 1:-1] > 0
        inner[:r] = inner[-r:] = False; inner[:, :r] = inner[:, -r:] = False; sy, sx = np.nonzero(inner)
        if len(sy) < 40:
            if src is None: continue
            break
        if not t.any(): continue
        X = a.copy(); ty, tx = np.nonzero(cv2.dilate(t.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0); at = np.full((h, w), -1); at[ty, tx] = np.arange(len(ty)); inside = t[ty, tx]; unknown = ~k & ~t; X[unknown] = 0
        if src is None:                                             # start from the rim inwards
            X[t] = soften(a, k, 1.5)[t]; my = mx = None
        else:
            py, px, pat = src; ph, pw = pat.shape; q = pat[np.minimum(ty // 2, ph - 1), np.minimum(tx // 2, pw - 1)]; q = np.where(q < 0, 0, q); my, mx = np.clip(py[q] * 2 + ty % 2, 0, h - 1), np.clip(px[q] * 2 + tx % 2, 0, w - 1); bad = ~inner[my, mx]; pick = rng.integers(len(sy), size=bad.sum()); my[bad], mx[bad] = sy[pick], sx[pick]; X[ty[inside], tx[inside]] = a[my[inside], mx[inside]]
        o = _grid(r, 1 if lv or len(ty) < 6000 else 2); depth = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3); sure = np.power(1.35, -np.minimum(depth[ty, tx], 14)).astype(np.float32)
        exact = src is None or len(ty) * min(len(sy), 5000) < 9e6
        for it in range(7 if src is None else 3 if lv else 2):
            P = _patches(X, ty, tx, o)
            if exact:
                if it == 0: pick = np.arange(len(sy)) if len(sy) <= 5000 else rng.choice(len(sy), 5000, False); cy, cx = sy[pick], sx[pick]; C = _patches(a, cy, cx, o); cc = (C * C).sum(1)
                best = np.concatenate([(cc - 2 * P[i:i + 1000] @ C.T).argmin(1) for i in range(0, len(P), 1000)]); my, mx = cy[best], cx[best]
            else:
                cost = lambda y, x, m=slice(None): ((_patches(a, y, x, o) - P[m]) ** 2).sum(1); now = cost(my, mx)
                for dy, dx, far in ((0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0), (0, 0, 2), (0, 0, 8), (0, 0, 40)):
                    if far: y, x = my + rng.integers(-far, far + 1, len(my)), mx + rng.integers(-far, far + 1, len(mx))
                    else: j = at[np.clip(ty + dy, 0, h - 1), np.clip(tx + dx, 0, w - 1)]; j = np.where(j < 0, np.arange(len(ty)), j); y, x = my[j] - dy, mx[j] - dx
                    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1); m = np.flatnonzero(inner[y, x] & ((y != my) | (x != mx)))
                    if len(m): c = cost(y[m], x[m], m); g = c < now[m] * .98; m = m[g]; my[m], mx[m], now[m] = y[m], x[m], c[g]
            if lv == 0 and it == 1 or (lv == 0 and exact and it >= 2): X[ty[inside], tx[inside]] = a[my[inside], mx[inside]]       # last: whole pixels, nothing averaged
            else:                                                   # every overlapping piece votes
                full = _grid(1); y, x = ty[:, None] + full[:, 0], tx[:, None] + full[:, 1]; ok = (y >= 0) & (y < h) & (x >= 0) & (x < w); ok &= t[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]; v = a[np.clip(my[:, None] + full[:, 0], 0, h - 1), np.clip(mx[:, None] + full[:, 1], 0, w - 1)][ok]; ix = (y * w + x)[ok]; s = np.repeat(sure[:, None], len(full), 1)[ok]; tot = np.bincount(ix, s, h * w).reshape(h, w); new = np.stack([np.bincount(ix, v[:, c] * s, h * w).reshape(h, w) for c in range(3)], -1) / np.maximum(tot, 1e-9)[..., None]; X[t] = new[t]
        src = my, mx, at; done = X
    return done if src is not None and done.shape == I.shape else None


class Atlas:
    """Small pictures side by side in one."""

    def __init__(self, side): self.im = np.zeros((side, side, 3), np.uint8); self.side, self.x, self.y, self.row = side, 0, 0, 0

    def put(self, im):
        h, w = im.shape[:2]
        if self.x + w > self.side: self.x, self.y, self.row = 0, self.y + self.row, 0
        if w > self.side or self.y + h > self.side: return None
        at = self.x, self.y; self.im[at[1]:at[1] + h, at[0]:at[0] + w] = im; self.x += w; self.row = max(self.row, h); return at


def paint(fill, views, V, nv, tint, lab, step, typical, limit=12., side=2048):
    """fill = (points, colours, triangles). A generator; returns (atlas picture, where each point lies in it, which points have texture)."""
    P, C, F = fill[0].astype(np.float64), fill[1], fill[2].astype(np.int64); n = len(P); up = np.arange(n); a, b = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]; a, b = np.r_[a, b], np.r_[b, a]
    for _ in range(400):
        new = up.copy(); np.minimum.at(new, a, up[b]); new = new[new]; new = new[new]
        if (new == up).all(): break
        up = new
    e = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); size = np.bincount(up[F[:, 0]], np.linalg.norm(e, axis=1) / 2, n); todo = [c for c in np.argsort(-size) if size[c] > 6 * step ** 2]
    order = np.argsort(up, kind="stable"); starts = np.searchsorted(up[order], todo); ends = np.searchsorted(up[order], todo, "right"); fo = np.argsort(up[F[:, 0]], kind="stable"); fk = up[F[:, 0]][fo]; fs, fe = np.searchsorted(fk, todo), np.searchsorted(fk, todo, "right")
    book, uv, on = Atlas(side), np.zeros((n, 2), np.float32), np.zeros(n, bool); shots = {}; t0 = time.time(); good = lab >= 0; VV, NN, LL, TT = V[good].astype(np.float32), nv[good], lab[good], tint[good]
    by = np.argsort(VV[:, 0]); VV, NN, LL, TT = VV[by], NN[by], LL[by], TT[by]; row = VV[:, 0]

    def shot(i):
        if i not in shots:
            if len(shots) > 40: shots.pop(next(iter(shots)))
            shots[i] = cv2.imdecode(np.asarray(views[i].k.jpg), 1)[..., ::-1]
        return shots[i]

    for c, (s0, s1, f0, f1) in enumerate(zip(starts, ends, fs, fe)):
        if time.time() - t0 > limit: break
        yield c / len(todo)
        ix = order[s0:s1]; Q = P[ix]; tri = F[fo[f0:f1]]; mid = Q.mean(0); cov = (Q - mid).T @ (Q - mid); U = np.linalg.eigh(cov)[1].T[::-1]; N = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        if np.mean(abs(N @ U[2])) < .6: continue                    # wrapped around something: no flat picture fits it
        q = (Q - mid) @ U.T; lo, hi = q[:, :2].min(0), q[:, :2].max(0); area = size[todo[c]]; pad = np.clip(.8 * np.sqrt(area), 14 * step, .6 * typical); lo, hi = lo - pad, hi + pad
        s = max(step / 3.2, np.sqrt(area / 60000), (hi - lo).max() / 900); W, H = np.ceil((hi - lo) / s).astype(int) + 1
        if W * H > 7e5: s *= np.sqrt(W * H / 7e5); W, H = np.ceil((hi - lo) / s).astype(int) + 1
        # the surface around it: how high it lies and which photo shows it
        R = np.linalg.norm(hi - lo) / 2 + np.ptp(q[:, 2]) + .1 * typical; mm = mid + (lo + hi) / 2 @ U[:2]; e0, e1 = np.searchsorted(row, (mm[0] - R, mm[0] + R)); near = e0 + np.flatnonzero((abs(VV[e0:e1, 2] - mm[2]) < R) & (abs(VV[e0:e1, 1] - mm[1]) < R)); o = (VV[near] - mid) @ U.T; m = np.flatnonzero((o[:, :2] > lo).all(1) & (o[:, :2] < hi).all(1) & (abs(o[:, 2]) < np.ptp(q[:, 2]) / 2 + max(4 * step, .06 * typical)) & (abs(NN[near] @ U[2]) > .7))
        if len(m) < 60: continue
        o, m = o[m], near[m]; cell = 1.5 * step; w, h = np.ceil((hi - lo) / cell).astype(int) + 1; g = np.floor((o[:, :2] - lo) / cell).astype(int); k = g[:, 1] * w + g[:, 0]; cnt = np.bincount(k, minlength=w * h); some = cnt.reshape(h, w) > 0
        z = (np.bincount(k, o[:, 2], w * h) / np.maximum(cnt, 1)).reshape(h, w, 1).astype(np.float32); tone = np.stack([np.bincount(k, TT[m, x], w * h) / np.maximum(cnt, 1) for x in range(3)], -1).reshape(h, w, 3).astype(np.float32); who = np.full(w * h, -1); who[k] = LL[m]; who = who.reshape(h, w)
        both = soften(np.concatenate([z, z, z], -1), some, 1.)[..., 0]; z = np.where(some, z[..., 0], both)
        gx, gy = (np.arange(W) * s / cell - .5).astype(np.float32), (np.arange(H) * s / cell - .5).astype(np.float32); mx_, my_ = np.meshgrid(gx, gy); Z = cv2.remap(z, mx_, my_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); near = np.clip(np.round(my_), 0, h - 1).astype(int), np.clip(np.round(mx_), 0, w - 1).astype(int); who, some = who[near], some[near]
        hole = np.zeros((H, W), np.uint8); xy = np.round(((P[tri] - mid) @ U[:2].T - lo) / s * 16).astype(np.int32)
        for t in xy: cv2.fillConvexPoly(hole, t, 1, lineType=cv2.LINE_8, shift=4)
        want = cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0; known = some & ~want; I = np.zeros((H, W, 3), np.float32); ys, xs = np.nonzero(known)
        if len(ys) < 400: continue
        world = mid + np.c_[lo[0] + xs * s, lo[1] + ys * s, Z[ys, xs]] @ U; w_ = who[ys, xs]; seen = np.zeros(len(ys), bool)
        for i in np.unique(w_):
            j = np.flatnonzero(w_ == i); v = views[i]; im = shot(i); u, y = v.pixels(v.local(world[j].astype(np.float32))); u, y = u * im.shape[1] / v.w - .5, y * im.shape[0] / v.h - .5; ok = (u > 1) & (y > 1) & (u < im.shape[1] - 2) & (y < im.shape[0] - 2); j, u, y = j[ok], u[ok], y[ok]
            if not len(j): continue
            L = 30000; px = np.concatenate([cv2.remap(im, u[e:e + L, None].astype(np.float32), y[e:e + L, None].astype(np.float32), cv2.INTER_LINEAR)[:, 0] for e in range(0, len(u), L)]); I[ys[j], xs[j]] = px * v.k.gain; seen[j] = True
        known[ys[~seen], xs[~seen]] = False
        if known.sum() < 400: continue
        # shades: the picture keeps the pattern, the broad light runs smoothly from rim to rim, as it is shown around the gap
        soft = cell / s * 1.6; T_ = cv2.remap(tone, mx_, my_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); I = I + (soften(T_, known, soft) - soften(I, known, soft)) * known[..., None]
        base = soften(I, known, max(6., pad / s * .45)); 
        try: out = weave(I - base, known, want, c)
        except (ValueError, IndexError, cv2.error): out = None     # one odd gap keeps its plain colours
        if out is None: continue
        x0, y0, x1, y1 = (xs_ := np.flatnonzero(want.any(0)))[0], (ys_ := np.flatnonzero(want.any(1)))[0], xs_[-1] + 1, ys_[-1] + 1; at = book.put(np.clip(out + base, 0, 255)[y0:y1, x0:x1].astype(np.uint8))
        if at is None: continue
        uv[ix] = ((q[:, :2] - lo) / s + .5 - [x0, y0] + at); on[ix] = True
    paint.note = f"{len(todo)} gaps, {c + 1 if todo else 0} looked at, {on.mean() * 100:.0f}% of points textured, {time.time() - t0:.1f}s"
    if not on.any(): return None
    top = min(side, book.y + book.row); return book.im[:top], uv / [side, top], on
