"""Render a first-person walk with exact ground truth, for testing without a phone.

A loop of gallery corridors with pictures, doors, benches and crates: walk round and come back to the start.
Light depends only on the place, never on the viewer, as in a real room.
Usage: python tools/make_walk.py out_dir [frames]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

W, H, F = 960, 720, 750.0
rng = np.random.default_rng(4)


def noise(n, octaves=6, persist=.62):
    a = np.zeros((n, n), np.float32); amp = 1.
    for o in range(octaves):
        k = 4 * 2 ** o
        g = rng.random((k, k), np.float32); g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        a += amp * cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC); amp *= persist
    return (a - a.min()) / (a.max() - a.min())


PAL = np.array([[60, 74, 196], [92, 168, 233], [105, 138, 58], [140, 90, 44], [214, 226, 235], [52, 46, 40], [168, 190, 120], [120, 110, 214]], np.float32)   # BGR


def hills(w, h):
    y = np.linspace(0, 1, h)[:, None, None]; top, low = PAL[rng.choice([3, 5, 0, 7])], PAL[rng.choice([1, 4])]; t = np.ascontiguousarray((top * (1 - y) + low * y) * np.ones((h, w, 1)), np.float32)
    cv2.circle(t, (int(w * rng.uniform(.25, .75)), int(h * rng.uniform(.25, .5))), int(h * .1), (225, 240, 250), -1, cv2.LINE_AA); c = PAL[rng.choice([2, 3, 5])]
    for k in range(4):
        r = cv2.resize(rng.random((1, 7 + 4 * k)).astype(np.float32), (w, 1), interpolation=cv2.INTER_CUBIC)[0] * h * .22 + h * (.42 + .14 * k)
        t = np.where((np.arange(h)[:, None] > r)[..., None], c * (.95 - .2 * k) + low * (.25 - .06 * k), t).astype(np.float32)
    return t * (.93 + .14 * cv2.resize(noise(512), (w, h))[..., None])


def shapes(w, h):
    t = np.ones((h, w, 3), np.float32) * PAL[4]
    for _ in range(9):
        c = PAL[rng.integers(0, 8)].tolist(); x, y, r = int(rng.uniform(0, w)), int(rng.uniform(0, h)), int(min(w, h) * rng.uniform(.08, .32))
        if rng.random() < .5: cv2.circle(t, (x, y), r, c, -1, cv2.LINE_AA)
        else: cv2.fillPoly(t, [np.int32(cv2.boxPoints(((x, y), (r * 2.4, r), float(rng.uniform(0, 180)))))], c, cv2.LINE_AA)
    return t


def words(w, h):
    a, b = PAL[rng.choice([0, 2, 3, 5])], PAL[4]; t = np.full((h, w, 3), a, np.uint8); k = str(rng.choice(["LEVEL 2", "GALLERY", "QUIET", "EXIT", "ROOM 14", "STUDIO", "LIBRARY"]))
    z = cv2.getTextSize(k, 0, 1, 3)[0]; f = w * .8 / z[0]; cv2.putText(t, k, (int(w * .1), int(h * .5)), 0, f, b.tolist(), max(2, int(f * 3)), cv2.LINE_AA)
    for i in range(4): cv2.rectangle(t, (int(w * .1), int(h * (.62 + .07 * i))), (int(w * rng.uniform(.4, .9)), int(h * (.635 + .07 * i))), b.tolist(), -1)
    return t


def tex_wall(c, low, m=365.7):
    """11.2 m of wall, 2.8 m high: paint, a rail, a skirting board, framed pictures and doors"""
    h, w = 1024, 4096; g = np.hstack([noise(1024, 8, .8) for _ in range(4)]); t = np.array(c, np.float32) * (.93 + .12 * g[..., None])
    rail = int(h - .95 * m); t[rail:] = np.array(low, np.float32) * (.92 + .13 * g[rail:, :, None]); t[rail - 14:rail] = np.array(c) * .97; t[rail:rail + 5] *= .72; t[-46:] = 214; t[-49:-46] = 120; x = 90
    while x < w - 420:
        if rng.random() < .2:                                                      # a door
            d = int(.9 * m); y = int(h - 2.1 * m); t[y - 26:h, x - 26:x + d + 26] = 208; col = np.array([92, 74, 58.]) if rng.random() < .5 else np.array([120, 142, 156.])
            t[y:h, x:x + d] = col * (.9 + .2 * g[y:h, x:x + d, None])
            for r0, r1 in ((.08, .45), (.53, .93)): cv2.rectangle(t, (x + 46, int(y + r0 * (h - y))), (x + d - 46, int(y + r1 * (h - y))), (col * .68).tolist(), 5, cv2.LINE_AA)
            cv2.circle(t, (x + d - 28, int(h - 1.0 * m)), 11, (150, 190, 205), -1, cv2.LINE_AA); x += d + int(rng.uniform(140, 300)); continue
        a, b = int(rng.uniform(.5, 1.1) * m), int(rng.uniform(.5, .95) * m); y = int(np.clip(h - 1.62 * m - b / 2, 30, rail - b - 40)); u = (12, 16)[rng.integers(0, 2)]
        sh = np.zeros((h, w), np.float32); sh[y + 10:y + b + 20, x + 8:x + a + 12] = 1; q = np.s_[y - 40:y + b + 70, max(0, x - 40):x + a + 60]; t[q] *= 1 - .4 * cv2.GaussianBlur(sh[q], (0, 0), 11)[..., None]
        t[y:y + b, x:x + a] = [(38, 36, 34), (70, 104, 140), (96, 150, 186)][rng.integers(0, 3)]; t[y + u:y + b - u, x + u:x + a - u] = 236; n = u + 26
        t[y + n:y + b - n, x + n:x + a - n] = [hills, shapes, words][rng.integers(0, 3)](a - 2 * n, b - 2 * n); x += a + int(rng.uniform(70, 260))
    return np.clip(t, 0, 255).astype(np.float32)


def tex_floor():
    t = np.zeros((2048, 2048, 3), np.float32); g = cv2.resize(noise(1024, 8, .8), (8192, 2048))[:, :2048]; f = noise(1024, 7, .7)
    for i in range(16):
        x = -int(rng.integers(0, 700))
        while x < 2048:
            n = int(rng.integers(500, 1000)); a, b = max(0, x), min(2048, x + n); o = int(rng.integers(0, 1900)); r = np.roll(g, o, 0)[i * 128:(i + 1) * 128, a:b]
            t[i * 128:(i + 1) * 128, a:b] = np.array([104, 148, 190.]) * rng.uniform(.8, 1.08) * (.8 + .36 * r[..., None]); t[i * 128:(i + 1) * 128, a:a + 4] *= .5; x += n
        t[i * 128:i * 128 + 4] *= .5
    return np.clip(t * (.92 + .16 * cv2.resize(f, (2048, 2048))[..., None]), 0, 255).astype(np.float32)


def tex_ceiling():
    """3 m square with a light panel in its middle"""
    n = noise(1024, 9, .95); t = np.array([222, 230, 233.], np.float32) * (.9 + .12 * n[..., None])
    for i in range(0, 1024, 205): t[i:i + 5] *= .8; t[:, i:i + 5] *= .8
    t[410:615, 205:820] = 1e3; t[404:410, 205:820] = t[615:621, 205:820] = 150; return t.astype(np.float32)


def tex_wood():
    n = noise(512, 7, .75); y = np.linspace(0, 60, 512)[:, None]
    t = np.array([88, 132, 178.])[None, None] * (.62 + .22 * np.sin(y + n * 9)[..., None] ** 2 + .3 * n[..., None])
    t[:, ::128] *= .45; t[:18] *= .6; t[-18:] *= .6
    return np.clip(t, 0, 255).astype(np.float32)


def tex_cloth(c): n = noise(512, 8, .95); t = np.array(c, np.float32) * (.75 + .5 * n[..., None]); t[:6] *= .6; t[:, :6] *= .6; return np.clip(t, 0, 255).astype(np.float32)


TEX = [tex_floor(), tex_wall((222, 230, 234), (176, 172, 150)), tex_wall((204, 214, 206), (128, 140, 108)), tex_wood(), tex_wall((206, 222, 236), (120, 136, 178)), tex_ceiling(), tex_cloth((140, 104, 52)), tex_cloth((60, 86, 176))]
# axis-aligned boxes: min, max, texture, metres per texture repeat. y is down, floor y=0, ceiling y=-2.8
B = []
def box(x0, y0, z0, x1, y1, z1, t, s): B.append((x0, y0, z0, x1, y1, z1, t, s))
box(-3, 0, -3, 13, .2, 15, 0, 2.4); box(-3, -3, -3, 13, -2.8, 15, 5, 3)
box(-1.7, -2.8, -3, -1.5, 0, 15, 1, 2.8); box(11.5, -2.8, -3, 11.7, 0, 15, 4, 2.8)
box(-3, -2.8, -1.7, 13, 0, -1.5, 4, 2.8); box(-3, -2.8, 13.5, 13, 0, 13.7, 1, 2.8)
box(1.5, -2.8, 1.5, 8.5, 0, 10.5, 2, 2.8)  # central block => loop corridor 3 m wide
for x, z, s in [(-1.1, 3, .8), (1.1, 5.6, .7), (-1.2, 8.4, .9), (3.2, 13.1, .9), (6, 11, .8), (11.1, 9.4, .8), (9, 7, .8), (11, 4, .9), (9, 2.4, .6), (7, -1.1, .9), (4, 1.1, .8), (1.6, -1.1, .7)]:
    box(x-s/2, -s, z-s/2, x+s/2, 0, z+s/2, 3, s)
box(-1.2, -1.5, 3-.2, -.95, -.8, 3+.2, 7, .6); box(10.9, -1.6, 9.2, 11.3, -.8, 9.6, 6, .6)
for x0, z0, x1, z1, t in [(3.6, -1.45, 5.4, -.8, 6), (10.85, 6, 11.45, 7.8, 7), (-1.45, 5.2, -.9, 6.8, 6), (7.3, 12.9, 8.9, 13.45, 7)]: box(x0, -.45, z0, x1, 0, z1, t, .8)      # benches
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
    side = np.where(ax == 0, -p[:, 2] * np.sign(d[:, 0]), p[:, 0] * np.sign(d[:, 2]))                       # so nothing reads backwards
    uv = np.where((ax == 1)[:, None], p[:, [0, 2]] + np.where(B[idx, 6] == 5, 1.5, 0)[:, None], np.stack([side, p[:, 1]], 1))
    for t in range(len(TEX)):
        m = B[idx, 6] == t; T = TEX[t]; n = T.shape[0]; wide = T.shape[1] / n
        for s in np.unique(B[B[:, 6] == t, 7]):
            q = m & (B[idx, 7] == s); c = np.mod(uv[q] / [s * wide, s], 1) * [T.shape[1], n]
            if not len(c): continue
            out[q] = np.concatenate([cv2.remap(T, x[:, :1].astype(np.float32), x[:, 1:].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(-1, 3)
                                     for x in np.array_split(c, len(c) // 30000 + 1)])
    # light panels in the ceiling, plus light bounced around the room
    N = np.zeros_like(p); N[np.arange(len(p)), ax] = -np.sign(d[np.arange(len(p)), ax]); lit = np.full(len(p), .7) + .14 * (ax == 1)
    for x, z in LAMPS:
        v = np.array([x, -2.75, z]) - p; r2 = (v ** 2).sum(1) + .25; near = r2 < 30; lit[near] += 1.15 * np.clip((v[near] * N[near]).sum(1), 0, None) * -v[near, 1] / r2[near] ** 2 * (1 - r2[near] / 30)
    lit[ax != 1] *= 1 - .3 * np.exp(p[ax != 1, 1] / .12); lit = np.where(best > 1e8, 0, lit); x = np.maximum(out * lit[:, None], np.where(out > 300, 250, 0)); x = np.where(x > 200, 255 - 55 * np.exp(-(x - 200) / 55), x)
    return np.clip(x, 0, 255).astype(np.uint8).reshape(H, W, 3), best.reshape(H, W).astype(np.float32)


LAMPS = [(x, z) for x in range(-3, 13, 3) for z in range(-3, 16, 3) if not (1.5 < x < 8.5 and 1.5 < z < 10.5)]


def job(a):
    i, M, out = a
    img, z = render(M); cv2.imwrite(f"{out}/{i:05d}.jpg", cv2.GaussianBlur(img, (3, 3), .6), [1, 88])
    if i % 10 == 0: np.save(f"{out}/{i:05d}.npy", z)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else 750
    T = path(n); np.save(out/"poses.npy", T)
    with Pool(5) as p: p.map(job, [(i, T[i], str(out)) for i in range(n)], chunksize=8)
