"""VGGT-1B's depth network in MLX, half precision (Meta, CC BY-NC 4.0: https://huggingface.co/facebook/VGGT-1B).

It looks at several photos together, which makes it far more exact than a pair at a time, but too slow for live use:
Wake lets it measure every keyframe again when the world is finished ("Best" quality).
"""
import json
import math
import struct
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.safetensors"
FILE = Path("~/.cache/wake/vggt-depth.safetensors").expanduser()
SIZE = (392, 294)          # 518 x 392 is a little more exact (2.5 against 3.1 cm on the test walk) but takes twice as long
MEAN, STD = mx.array([.485, .456, .406]), mx.array([.229, .224, .225])
fast = mx.fast


def ready(): return FILE.exists()


def fetch(tell=lambda f: None, source=None):
    """Download only the parts Wake needs (3.8 of 5 GB) and keep them in half precision (1.9 GB)."""
    def read(a, b):
        if source:
            with open(source, "rb") as f: f.seek(a); return f.read(b - a)
        for go in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60) as r: d = r.read()
                if len(d) == b - a: return d
            except OSError:
                if go == 3: raise
        raise OSError("the download was cut short")
    n = struct.unpack("<Q", read(0, 8))[0]; head = json.loads(read(8, 8 + n)); base = 8 + n
    want = sorted((v["data_offsets"], k, v["shape"]) for k, v in head.items() if k.startswith(("aggregator.", "depth_head.")))
    total, done, out, i = sum(o[1] - o[0] for o, _, _ in want), 0, {}, 0
    while i < len(want):
        j = i + 1
        while j < len(want) and want[j][0][0] == want[j - 1][0][1] and want[j][0][1] - want[i][0][0] < 64 << 20: j += 1
        a = want[i][0][0]; d = read(base + a, base + want[j - 1][0][1])
        for (x, y), k, shape in want[i:j]: out[k] = mx.array(np.frombuffer(d[x - a:y - a], np.float32).reshape(shape).astype(np.float16))
        done += len(d); i = j; tell(done / total)
    FILE.parent.mkdir(parents=True, exist_ok=True); part = FILE.with_name("part.safetensors"); mx.save_safetensors(str(part), out); part.rename(FILE)


def shrink(src, dst):
    """Weights of an antialiased bicubic resize from src to dst samples (as PIL and torch do it)."""
    r = src / dst; s = max(r, 1.); c = (np.arange(dst) + .5) * r - .5; x = np.abs((np.arange(src)[None] - c[:, None]) / s); a = -.5
    w = np.where(x < 1, (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1, np.where(x < 2, a * (x ** 3 - 5 * x ** 2 + 8 * x - 4), 0)); return w / w.sum(1, keepdims=True)


def stretch(x, h, w):
    """Bilinear resize of NHWC with aligned corners."""
    H, W = x.shape[1:3]; y = mx.linspace(0, H - 1, h); y0 = mx.minimum(mx.floor(y), max(H - 2, 0)).astype(mx.int32); f = (y - y0)[None, :, None, None].astype(x.dtype); x = x[:, y0] * (1 - f) + x[:, mx.minimum(y0 + 1, H - 1)] * f
    y = mx.linspace(0, W - 1, w); y0 = mx.minimum(mx.floor(y), max(W - 2, 0)).astype(mx.int32); f = (y - y0)[None, None, :, None].astype(x.dtype); return x[:, :, y0] * (1 - f) + x[:, :, mx.minimum(y0 + 1, W - 1)] * f


class Depth:
    def __init__(self): self.w = mx.load(str(FILE))

    def _block(self, p, x, heads=16, rope=None, eps=1e-5):
        w = self.w; B, N, C = x.shape; ln = lambda k, y, e=eps: fast.layer_norm(y, w[k + ".weight"], w[k + ".bias"], e); lin = lambda k, y: y @ w[k + ".weight"].T + w[k + ".bias"]
        q, k, v = [t.transpose(0, 2, 1, 3) for t in mx.split(lin(p + "attn.qkv", ln(p + "norm1", x)).reshape(B, N, 3 * heads, C // heads), 3, axis=2)]
        if rope is not None:
            q, k = ln(p + "attn.q_norm", q, 1e-5), ln(p + "attn.k_norm", k, 1e-5); c, s, flip, sign = rope; q, k = [t * c + t[..., flip] * sign * s for t in (q, k)]
        x = x + lin(p + "attn.proj", fast.scaled_dot_product_attention(q, k, v, scale=(C // heads) ** -.5).transpose(0, 2, 1, 3).reshape(B, N, C)) * w[p + "ls1.gamma"]
        return x + lin(p + "mlp.fc2", nn.gelu(lin(p + "mlp.fc1", ln(p + "norm2", x)))) * w[p + "ls2.gamma"]

    def _conv(self, p, x, pad=0, stride=1):
        w = self.h; y = mx.conv2d(x, w[p + ".weight"], stride, pad); return y + w[p + ".bias"] if p + ".bias" in w else y

    def _where(self, x, aspect):
        h, w, C = x.shape[1:]; d = math.hypot(aspect, 1); u = np.linspace(-1, 1, w) * aspect / d * (w - 1) / w; v = np.linspace(-1, 1, h) / d * (h - 1) / h; o = 100. ** -(np.arange(C // 4) / (C / 4))
        e = lambda p: np.concatenate([np.sin(p[:, None] * o), np.cos(p[:, None] * o)], 1); g = np.concatenate([np.broadcast_to(e(u)[None], (h, w, C // 2)), np.broadcast_to(e(v)[:, None], (h, w, C // 2))], -1); return x + mx.array(g.astype(np.float32)) * .1

    def __call__(self, photos):
        """photos: S x H x W x 3 RGB bytes, sides divisible by 14 -> depth, confidence (S x H x W), all in one common scale."""
        w = self.w; S, H, W = photos.shape[:3]; h, l = H // 14, W // 14; half = mx.float16; a = "aggregator."; pe = a + "patch_embed."
        x = ((mx.array(photos).astype(mx.float32) / 255 - MEAN) / STD).astype(half); x = mx.conv2d(x, w[pe + "patch_embed.proj.weight"].transpose(0, 2, 3, 1), 14) + w[pe + "patch_embed.proj.bias"]; x = x.reshape(S, h * l, -1)
        pos = np.array(w[pe + "pos_embed"].astype(mx.float32))[0]; n = int(math.sqrt(len(pos) - 1)); grid = pos[1:].reshape(n, n, -1)
        if (h, l) != (n, n): grid = np.einsum("ya,xb,abc->yxc", shrink(n, h), shrink(n, l), grid)
        x = x + mx.array(grid.reshape(h * l, -1).astype(np.float16)); wide = lambda t: mx.broadcast_to(t, (S, *t.shape[1:]))
        x = mx.concatenate([wide(w[pe + "cls_token"] + mx.array(pos[:1][None].astype(np.float16))), wide(w[pe + "register_tokens"]), x], 1)
        for i in range(24):
            x = self._block(f"{pe}blocks.{i}.", x, eps=1e-6)
            if i % 6 == 5: mx.eval(x)
        x = fast.layer_norm(x, w[pe + "norm.weight"], w[pe + "norm.bias"], 1e-6)[:, 5:]
        first = lambda t: mx.concatenate([t[0, :1], mx.broadcast_to(t[0, 1:2], (S - 1, *t.shape[2:]))]); x = mx.concatenate([first(w[a + "camera_token"]), first(w[a + "register_token"]), x], 1); P = x.shape[1]
        yy, xx = [np.r_[np.zeros(5), g.ravel() + 1] for g in np.mgrid[:h, :l]]; o = 1 / 100 ** (np.arange(0, 32, 2) / 32); ang = np.concatenate([np.tile(p[:, None] * o, 2) for p in (yy, xx)], 1)
        flip = mx.array(np.r_[16:32, 0:16, 48:64, 32:48]); sign = mx.array(np.tile(np.r_[-np.ones(16), np.ones(16)], 2).astype(np.float16)); c, s = mx.array(np.cos(ang).astype(np.float16)), mx.array(np.sin(ang).astype(np.float16)); one, all_ = (c, s, flip, sign), (mx.tile(c, (S, 1)), mx.tile(s, (S, 1)), flip, sign); keep = []
        for i in range(24):
            x = self._block(f"{a}frame_blocks.{i}.", x, rope=one); f = x; x = self._block(f"{a}global_blocks.{i}.", x.reshape(1, S * P, -1), rope=all_).reshape(S, P, -1); mx.eval(x, f)
            if i in (4, 11, 17, 23): keep.append(mx.concatenate([f, x], -1)[:, 5:]); mx.eval(keep[-1])
        # the head runs in full precision, one photo at a time
        self.h = {}; d = "depth_head."
        for k, v in w.items():
            if k.startswith(d): v = v.astype(mx.float32); self.h[k[len(d):]] = v if v.ndim < 4 else v.transpose(1, 2, 3, 0) if k in (d + "resize_layers.0.weight", d + "resize_layers.1.weight") else v.transpose(0, 2, 3, 1)
        out = [self._head([k[i:i + 1].astype(mx.float32) for k in keep], h, l) for i in range(S)]; mx.clear_cache(); return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])

    def _head(self, keep, h, l):
        w, cv, f = self.h, self._conv, []; asp = l / h
        for i, x in enumerate(keep):
            x = fast.layer_norm(x, w["norm.weight"], w["norm.bias"], 1e-5).reshape(1, h, l, -1); x = self._where(cv(f"projects.{i}", x), asp)
            if i < 2:
                g = 4 >> i; x = mx.conv_transpose2d(x, self._up(i), g) + w[f"resize_layers.{i}.bias"]
            elif i == 3: x = cv("resize_layers.3", x, 1, 2)
            f.append(cv(f"scratch.layer{i + 1}_rn", x, 1))
        y = None

        def res(p, x): x = nn.relu(x); return x + cv(p + ".conv2", nn.relu(cv(p + ".conv1", x, 1)), 1)      # (the original's relu works in place, so the shortcut sees it too)

        for i in (3, 2, 1, 0):
            p = f"scratch.refinenet{i + 1}"; y = f[i] if y is None else y + res(p + ".resConfUnit1", f[i]); y = res(p + ".resConfUnit2", y); size = f[i - 1].shape[1:3] if i else (2 * y.shape[1], 2 * y.shape[2]); y = cv(p + ".out_conv", stretch(y, *size)); mx.eval(y)
        y = self._where(stretch(cv("scratch.output_conv1", y, 1), h * 14, l * 14), asp); y = cv("scratch.output_conv2.2", nn.relu(cv("scratch.output_conv2.0", y, 1))); z, c = mx.exp(y[0, ..., 0]), 1 + mx.exp(y[0, ..., 1]); mx.eval(z, c); return np.array(z), np.array(c)

    def _up(self, i):
        return self.h[f"resize_layers.{i}.weight"]
