"""One picture to a 3D shape: TripoSR (Tripo AI and Stability AI, MIT licence), written for Apple's GPU with MLX."""
import math

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np

RADIUS = .87


class Attention(nn.Module):
    def __init__(self, dim, ctx, heads, bias=False):
        super().__init__(); self.heads = heads
        self.to_q, self.to_k, self.to_v, self.to_out = nn.Linear(dim, dim, bias), nn.Linear(ctx, dim, bias), nn.Linear(ctx, dim, bias), nn.Linear(dim, dim)

    def __call__(self, x, ctx=None):
        ctx = x if ctx is None else ctx; cut = lambda t: t.reshape(t.shape[0], t.shape[1], self.heads, -1).transpose(0, 2, 1, 3); q, k, v = cut(self.to_q(x)), cut(self.to_k(ctx)), cut(self.to_v(ctx))
        return self.to_out(mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -.5).transpose(0, 2, 1, 3).reshape(x.shape))


class Look(nn.Module):                                          # one layer of the picture reader, a DINO ViT-B/16
    def __init__(self, d=768):
        super().__init__(); self.norm1, self.norm2, self.attn, self.up, self.down = nn.LayerNorm(d, 1e-12), nn.LayerNorm(d, 1e-12), Attention(d, d, 12, True), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def __call__(self, x): x = x + self.attn(self.norm1(x)); return x + self.down(nn.gelu(self.up(self.norm2(x))))


class Block(nn.Module):
    def __init__(self, d=1024, ctx=768):
        super().__init__(); self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d) for _ in range(3)); self.attn1, self.attn2 = Attention(d, d, 16), Attention(d, ctx, 16); self.up, self.down = nn.Linear(d, 8 * d), nn.Linear(4 * d, d)
    def __call__(self, x, ctx):
        x = x + self.attn1(self.norm1(x)); x = x + self.attn2(self.norm2(x), ctx); a, g = mx.split(self.up(self.norm3(x)), 2, -1); return x + self.down(a * nn.gelu(g))


class TripoSR(nn.Module):
    def __init__(self):
        super().__init__(); self.patch = nn.Conv2d(3, 768, 16, 16); self.cls = mx.zeros((1, 1, 768)); self.place = mx.zeros((1, 1025, 768)); self.look = [Look() for _ in range(12)]; self.seen = nn.LayerNorm(768, 1e-12)
        self.planes = mx.zeros((3, 1024, 32, 32)); self.norm = nn.GroupNorm(32, 1024, 1e-6, pytorch_compatible=True); self.inn, self.out = nn.Linear(1024, 1024), nn.Linear(1024, 1024); self.blocks = [Block() for _ in range(16)]
        self.grow = nn.ConvTranspose2d(1024, 40, 2, 2); self.mlp = [nn.Linear(120, 64)] + [nn.Linear(64, 64) for _ in range(8)] + [nn.Linear(64, 4)]

    def __call__(self, img):
        """img: 512 x 512 x 3, 0 to 1, the object on mid grey. Returns the three planes, 3 x 64 x 64 x 40."""
        x = (img[None] - mx.array([.485, .456, .406])) / mx.array([.229, .224, .225]); x = self.patch(x).reshape(1, -1, 768); x = mx.concatenate([self.cls, x], 1) + self.place
        for b in self.look: x = b(x)
        x = self.seen(x); t = rest = self.planes.transpose(0, 2, 3, 1).reshape(1, -1, 1024); t = self.inn(self.norm(t))
        for b in self.blocks: t = b(t, x)
        return self.grow((self.out(t) + rest).reshape(3, 32, 32, 1024))

    def ask(self, planes, p):
        """Density and colour at points p, N x 3, within the radius."""
        p = p / RADIUS; n = planes.shape[1]; got = []
        for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):   # a runs across the plane, b down it
            x, y = (p[:, a] + 1) * n / 2 - .5, (p[:, b] + 1) * n / 2 - .5; x0, y0 = mx.floor(x), mx.floor(y); fx, fy = (x - x0)[:, None], (y - y0)[:, None]; f = 0
            for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                i, j = x0 + dx, y0 + dy; ok = ((i >= 0) & (i < n) & (j >= 0) & (j < n))[:, None]; f = f + mx.where(ok, planes[k][mx.clip(j, 0, n - 1).astype(mx.int32), mx.clip(i, 0, n - 1).astype(mx.int32)], 0) * w
            got.append(f)
        x = mx.concatenate(got, -1)
        for l in self.mlp[:-1]: x = nn.silu(l(x))
        x = self.mlp[-1](x); return mx.exp(x[:, 0] - 1), mx.sigmoid(x[:, 1:])


def convert(src, dst):
    """The released checkpoint, read without running anything stored in it, to safetensors."""
    from .pth import load_pth
    out, t = {}, load_pth(src)
    def put(a, b, v): out[a] = v.astype(np.float16) if v.dtype == np.float32 else v
    names = {"attention.attention.query": "attn.to_q", "attention.attention.key": "attn.to_k", "attention.attention.value": "attn.to_v", "attention.output.dense": "attn.to_out", "intermediate.dense": "up", "output.dense": "down", "layernorm_before": "norm1", "layernorm_after": "norm2"}
    for k, v in t.items():
        v = np.asarray(v); e = "image_tokenizer.model."
        if k.startswith(e + "pooler"): continue
        if k == e + "embeddings.cls_token": n = "cls"
        elif k == e + "embeddings.position_embeddings": n, v = "place", _place(v)
        elif k.startswith(e + "embeddings.patch_embeddings.projection."): n = "patch." + k.rsplit(".", 1)[1]; v = v.transpose(0, 2, 3, 1) if v.ndim == 4 else v
        elif k.startswith(e + "layernorm."): n = "seen." + k.rsplit(".", 1)[1]
        elif k.startswith(e + "encoder.layer."): i, r = k[len(e + "encoder.layer."):].split(".", 1); a, w = r.rsplit(".", 1); n = f"look.{i}.{names[a]}.{w}"
        elif k == "tokenizer.embeddings": n = "planes"
        elif k.startswith("backbone.norm."): n = k[9:]
        elif k.startswith("backbone.proj_in."): n = k.replace("backbone.proj_in", "inn")
        elif k.startswith("backbone.proj_out."): n = k.replace("backbone.proj_out", "out")
        elif k.startswith("backbone.transformer_blocks."): n = k.replace("backbone.transformer_blocks", "blocks").replace("ff.net.0.proj", "up").replace("ff.net.2", "down").replace("to_out.0", "to_out")
        elif k.startswith("post_processor.upsample."): n = "grow." + k.rsplit(".", 1)[1]; v = v.transpose(1, 2, 3, 0) if v.ndim == 4 else v
        elif k.startswith("decoder.layers."): _, _, i, w = k.split("."); n = f"mlp.{int(i) // 2}.{w}"
        else: raise ValueError(f"unexpected weight {k}")
        put(n, k, v)
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, dst)


def _place(v):
    """Stretch the picture reader's 14 x 14 positions to the 32 x 32 used here, as the original does (bicubic, a = -0.75)."""
    n, m = 14, 32; s = n / m; W = np.zeros((m, n)); a = -.75
    for i in range(m):
        x = (i + .5) * s - .5; b = math.floor(x)
        for j in range(b - 1, b + 3):
            d = abs(x - j); W[i, min(max(j, 0), n - 1)] += (a + 2) * d ** 3 - (a + 3) * d * d + 1 if d <= 1 else a * d ** 3 - 5 * a * d * d + 8 * a * d - 4 * a
    g = np.einsum("ai,bj,ijc->abc", W, W, v[0, 1:].reshape(n, n, -1)); return np.concatenate([v[0, :1], g.reshape(m * m, -1)]).astype(np.float32)[None]


def cutout(img, finder=None):
    """Find the thing in a photo (8-bit BGR, or BGRA with its own mask) and set it on grey the way the model was taught. Returns the picture and the mask."""
    if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4 and img[..., 3].min() < 128: mask = img[..., 3].astype(np.float32) / 255; img = img[..., :3]
    else:
        img = img[..., :3]; k = 480 / max(img.shape[:2]); small = cv2.resize(img, None, fx=min(k, 1), fy=min(k, 1), interpolation=cv2.INTER_AREA); h, w = small.shape[:2]
        rim = np.concatenate([small[:3].reshape(-1, 3), small[-3:].reshape(-1, 3), small[:, :3].reshape(-1, 3), small[:, -3:].reshape(-1, 3)]).astype(np.float32); mid = np.median(rim, 0)
        if np.abs(rim - mid).max(1).mean() < 10:                # a plain backdrop: anything different from it is the object
            far = np.abs(cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32) - mid).max(2); m = (far > max(14, 3 * np.abs(rim - mid).max(1).mean())).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); edge = np.zeros((h + 2, w + 2), np.uint8); hole = np.pad(m, 1); cv2.floodFill(hole, None, (0, 0), 2); m = (hole[1:-1, 1:-1] != 2).astype(np.uint8)
        elif finder:                                            # ISNet (Apache 2.0), which knows what the main thing in a photo is
            x = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255 - .5; y = finder.run(None, {finder.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
            y = cv2.resize((y - y.min()) / max(np.ptp(y), 1e-6), (w, h), interpolation=cv2.INTER_AREA); m = (y > .5).astype(np.uint8)
        else:
            m = np.full((h, w), cv2.GC_PR_FGD, np.uint8); b = max(2, round(min(h, w) * .04)); m[:b] = m[-b:] = cv2.GC_BGD; m[:, :b] = m[:, -b:] = cv2.GC_BGD; cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK); m = ((m == 1) | (m == 3)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1: big = st[1:, 4].max(); m = np.isin(lab, 1 + np.flatnonzero(st[1:, 4] > big * .05)).astype(np.uint8)
        mask = np.clip(cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0), img.shape[1::-1], interpolation=cv2.INTER_LINEAR), 0, 1)
    ys, xs = np.nonzero(mask > .5)
    if len(ys) < 200: raise ValueError("No clear object was found in that picture. Try one thing in front of a plain background.")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; h, w = y1 - y0, x1 - x0; side = round(max(h, w) / .85); out = np.full((side, side, 3), 127.5, np.float32); a = mask[y0:y1, x0:x1, None]; oy, ox = (side - h) // 2, (side - w) // 2
    out[oy:oy + h, ox:ox + w] = img[y0:y1, x0:x1] * a + 127.5 * (1 - a); return cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA)[..., ::-1].copy() / 255, mask


def surface(d, g):
    """Surface nets on a dense block of numbers, positive inside. Returns points and triangles facing outwards."""
    d = np.pad(d, 1, constant_values=-9.); n = d.shape[0]; O = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]; at = lambda o: d[o[0]:n - 1 + o[0], o[1]:n - 1 + o[1], o[2]:n - 1 + o[2]]
    neg = np.zeros((n - 1,) * 3, np.int8)
    for o in O: neg += at(o) > 0
    x, y, z = np.nonzero((neg > 0) & (neg < 8)); ids = np.full((n - 1,) * 3, -1, np.int32); ids[x, y, z] = np.arange(len(x)); val = {o: d[x + o[0], y + o[1], z + o[2]] for o in O}; pos, cnt = np.zeros((len(x), 3)), np.zeros(len(x))
    for o in O:
        for ax in range(3):
            if o[ax]: continue
            q = list(o); q[ax] = 1; a, b = val[o], val[tuple(q)]; m = (a > 0) != (b > 0); t = np.where(m, a / np.where(m, a - b, 1), 0); cnt += m
            for k in range(3): pos[:, k] += np.where(m, o[k] + (t if k == ax else 0), 0)
    V = np.stack([x, y, z], 1) + pos / cnt[:, None] - 1; F = []
    for ax in range(3):
        o = [0, 0, 0]; o[ax] = 1; lo = d[tuple(slice(1, n - 1) for _ in range(3))]; hi = d[tuple(slice(1 + o[k], n - 1 + o[k]) for k in range(3))]; c = np.argwhere((lo > 0) != (hi > 0)) + 1; out = d[tuple(c.T)] > 0; u, w = (ax + 1) % 3, (ax + 2) % 3; quad = []
        for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)): h = c.copy(); h[:, u] -= du; h[:, w] -= dw; quad.append(ids[tuple(h.T)])
        q = np.stack(quad, 1); q[~out] = q[~out][:, ::-1]; F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return g[0] + V * (g[1] - g[0]), np.concatenate(F)


def shape(net, picture, n=224, say=lambda *_: None):
    """A cut-out picture to points (x to the right, y away, z up), triangles and colours."""
    planes = net(mx.array(picture)); mx.eval(planes); say(.35)
    g = np.linspace(-RADIUS, RADIUS, 64, dtype=np.float32); ask = lambda p: np.array(net.ask(planes, mx.array(p.astype(np.float32)))[0], np.float32)
    rough = np.concatenate([ask(np.stack(np.meshgrid(g[i:i + 16], g, g, indexing="ij"), -1).reshape(-1, 3)) for i in range(0, 64, 16)]).reshape(64, 64, 64)
    # look closely only near the rough surface
    near = cv2.dilate((rough > 1.5).astype(np.uint8).reshape(64, -1), np.ones((3, 1), np.uint8)).reshape(64, 64, 64); near = np.stack([cv2.dilate(a, np.ones((3, 3), np.uint8)) for a in near]) > 0
    f = np.linspace(-RADIUS, RADIUS, n, dtype=np.float32); d = np.full((n, n, n), -9., np.float32); cell = np.clip(np.round((f + RADIUS) / (2 * RADIUS) * 63).astype(int), 0, 63); where = np.argwhere(near[np.ix_(cell, cell, cell)]); say(.45)
    for i in range(0, len(where), 400_000): w = where[i:i + 400_000]; d[tuple(w.T)] = np.log(np.maximum(ask(f[w]), 1e-4)) - math.log(25); say(.45 + .4 * min(1, (i + 4e5) / len(where)))
    if not (d > 0).any(): raise ValueError("The model saw no solid thing in that picture.")
    V, F = surface(d, f); say(.9)
    from .fuse import tidy
    T, F2, *_ = tidy(V.astype(np.float32), F.astype(np.int32), len(F) // 50)          # drops loose bits and renumbers
    C = np.concatenate([np.array(net.ask(planes, mx.array(T[i:i + 200_000]))[1], np.float32) for i in range(0, len(T), 200_000)]); return np.stack([T[:, 1], -T[:, 0], T[:, 2]], 1), F2, np.clip(C, 0, 1)
