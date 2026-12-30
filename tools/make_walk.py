"""Render a first-person walk with exact ground truth, for testing without a phone.

A loop of corridors with crates, pillars and posters: walk round and come back to the start.
Usage: python tools/make_walk.py out_dir [frames]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

W, H, F = 640, 480, 500.0
rng = np.random.default_rng(4)


def noise(n, octaves=6, persist=.62):
    a = np.zeros((n, n), np.float32); amp = 1.
    for o in range(octaves):
        k = 4 * 2 ** o
        g = rng.random((k, k), np.float32); g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        a += amp * cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC); amp *= persist
    return (a - a.min()) / (a.max() - a.min())


def tex_plaster(c):
    t = np.ascontiguousarray(np.clip(np.array(c)[None, None] * (.72 + .4 * noise(1024)[..., None]), 0, 255).astype(np.uint8))
    for _ in range(26):  # posters
        x, y = rng.integers(0, 900), rng.integers(150, 720); w, h = rng.integers(60, 170, 2)
        t[y:y+h, x:x+w] = 245; col = rng.integers(30, 230, (3, 3))
        img = cv2.resize(col[rng.integers(0, 3, (5, 4))].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[:max(1, h-14), :max(1, w-14)]
        s = t[y+7:y+7+img.shape[0], x+7:x+7+img.shape[1]]; s[:] = img[:s.shape[0], :s.shape[1]]
        cv2.putText(t, "".join(rng.choice(list("ABCEHKRSTX"), 3)), (int(x)+10, int(y)+int(h)//2), 0, .8, (20, 20, 20), 2)
    t = t.astype(np.float32); t[-60:] *= .5
    return np.clip(t, 0, 255).astype(np.float32)


def tex_tiles():
    t = np.array([150, 160, 168.])[None, None] * (.6 + .6 * noise(1024)[..., None])
    for i in range(0, 1024, 128): t[i:i+5] *= .45; t[:, i:i+5] *= .45
    for i in range(8):
        for j in range(8): t[i*128+5:(i+1)*128, j*128+5:(j+1)*128] *= .75 + .4 * rng.random()
    return np.clip(t, 0, 255).astype(np.float32)


def tex_wood():
    n = noise(512); y = np.linspace(0, 60, 512)[:, None]
    t = np.array([70, 120, 175.])[None, None] * (.55 + .3 * np.sin(y + n * 9)[..., None] ** 2 + .3 * n[..., None])
    t[:, ::128] *= .3; t[:18] *= .5; t[-18:] *= .5
    return np.clip(t, 0, 255).astype(np.float32)


TEX = [tex_tiles(), tex_plaster((205, 215, 220)), tex_plaster((190, 200, 170)), tex_wood(), tex_plaster((160, 180, 215))]
# axis-aligned boxes: min, max, texture, metres per texture repeat. y is down, floor y=0, ceiling y=-2.8
B = []
def box(x0, y0, z0, x1, y1, z1, t, s): B.append((x0, y0, z0, x1, y1, z1, t, s))
box(-3, 0, -3, 13, .2, 15, 0, 2.4); box(-3, -3, -3, 13, -2.8, 15, 2, 5)
box(-1.7, -2.8, -3, -1.5, 0, 15, 1, 2.8); box(11.5, -2.8, -3, 11.7, 0, 15, 4, 2.8)
box(-3, -2.8, -1.7, 13, 0, -1.5, 4, 2.8); box(-3, -2.8, 13.5, 13, 0, 13.7, 1, 2.8)
box(1.5, -2.8, 1.5, 8.5, 0, 10.5, 2, 2.8)  # central block => loop corridor 3 m wide
for x, z, s in [(-1.1, 3, .8), (1.1, 5.6, .7), (-1.2, 8.4, .9), (3.2, 13.1, .9), (6, 11, .8), (11.1, 9.4, .8), (9, 7, .8), (11, 4, .9), (9, 2.4, .6), (7, -1.1, .9), (4, 1.1, .8), (1.6, -1.1, .7)]:
    box(x-s/2, -s, z-s/2, x+s/2, 0, z+s/2, 3, s)
box(-1.2, -1.5, 3-.2, -.95, -.8, 3+.2, 4, 1); box(10.9, -1.6, 9.2, 11.3, -.8, 9.6, 1, 1)
B = np.array(B, np.float64)

WAY = np.array([[0, 0], [0, 4], [0, 8], [0, 11.6], [1.2, 12], [5, 12], [9, 12], [10, 11], [10, 7], [10, 3], [10, .9], [8.8, 0], [5, 0], [1.2, 0], [0, .8], [0, 4]], float)


def path(n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(WAY, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    P = np.stack([np.interp(s, d, WAY[:, i]) for i in (0, 1)], 1)
    k = max(3, int(n / d[-1] * 1.6)) | 1; g = np.hanning(k + 2)[1:-1]; g /= g.sum()
    P = np.stack([np.convolve(np.pad(P[:, i], k//2, mode="edge"), g, "valid") for i in (0, 1)], 1)
    ahead = P[np.minimum(np.arange(n) + int(n / d[-1] * .9) + 1, n-1)] - P
    ahead[-int(n/d[-1]) - 2:] = [0, 1]
    yaw = np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 1])); yaw = np.convolve(np.pad(yaw, k//2, mode="edge"), g, "valid")
    T = []
    for i in range(n):
        ph = s[i] / .75 * np.pi
        y, p, r = yaw[i] + .03*np.sin(ph*.5), -.06 + .015*np.sin(ph), .012*np.sin(ph*.5+1)
        Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        M = np.eye(4); M[:3, :3] = Ry @ Rx @ Rz; M[:3, 3] = [P[i, 0], -1.5 + .025*np.sin(ph*2), P[i, 1]]; T.append(M)
    return np.array(T)


def render(M):
    u, v = np.meshgrid(np.arange(W) + .5 - W/2, np.arange(H) + .5 - H/2)
    d = np.stack([u/F, v/F, np.ones_like(u)], -1).reshape(-1, 3) @ M[:3, :3].T; o = M[:3, 3]
    best = np.full(len(d), 1e9); idx = np.zeros(len(d), int); ax = np.zeros(len(d), int)
    inv = 1 / np.where(abs(d) < 1e-9, 1e-9, d)
    for i, b in enumerate(B):
        a, c = (b[:3] - o) * inv, (b[3:6] - o) * inv
        lo, hi = np.minimum(a, c), np.maximum(a, c); t = lo.max(1); hit = (t < hi.min(1)) & (t > 1e-3) & (t < best)
        best[hit] = t[hit]; idx[hit] = i; ax[hit] = lo.argmax(1)[hit]
    p = o + d * best[:, None]; out = np.zeros((len(d), 3), np.float32)
    uv = np.where((ax == 1)[:, None], p[:, [0, 2]], np.where((ax == 0)[:, None], p[:, [2, 1]], p[:, [0, 1]]))
    for t in range(len(TEX)):
        m = B[idx, 6] == t; T = TEX[t]; n = T.shape[0]
        for s in np.unique(B[B[:, 6] == t, 7]):
            q = m & (B[idx, 7] == s); c = np.mod(uv[q] / s, 1) * n
            if not len(c): continue
            out[q] = np.concatenate([cv2.remap(T, x[:, :1].astype(np.float32), x[:, 1:].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(-1, 3)
                                     for x in np.array_split(c, len(c) // 30000 + 1)])
    shade = np.array([.82, 1., .92])[ax] * np.clip(1.15 - best * .035, .35, 1.1)
    return np.clip(out * shade[:, None], 0, 255).astype(np.uint8).reshape(H, W, 3), best.reshape(H, W).astype(np.float32)


def job(a):
    i, M, out = a
    img, z = render(M); cv2.imwrite(f"{out}/{i:05d}.jpg", cv2.GaussianBlur(img, (3, 3), .6), [1, 90])
    if i % 10 == 0: np.save(f"{out}/{i:05d}.npy", z)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else 750
    T = path(n); np.save(out/"poses.npy", T)
    with Pool(5) as p: p.map(job, [(i, T[i], str(out)) for i in range(n)], chunksize=8)
