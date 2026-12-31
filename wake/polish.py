"""Polish: clean up one rendered view of the world with NVIDIA's Difix (CVPR 2025), in one diffusion step, ported to MLX.

Difix is under the NVIDIA License: research and evaluation only, not commercial. The weights come straight from NVIDIA's page.
It may invent small detail, such as writing, so the result is only ever a picture on top of the view, never part of the map.
"""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

REPO = "nvidia/difix"
FILES = {"unet/diffusion_pytorch_model.safetensors": 3463726504, "vae/diffusion_pytorch_model.safetensors": 338717612}
T, SCALE = 199, .18215


def convert(folder, out):
    """Merge the small adapters, turn convolutions channels-last, halve the precision."""
    W = {}
    v = mx.load(str(folder / "vae/diffusion_pytorch_model.safetensors"))
    for k, a in v.items():
        if ".lora_" in k: continue
        n = k.replace(".base_layer", ""); s = n.removesuffix(".weight")
        if n.endswith(".weight") and f"{s}.lora_A.vae_skip.weight" in v:                 # rank 4, alpha 8: twice B x A
            A, B = v[f"{s}.lora_A.vae_skip.weight"], v[f"{s}.lora_B.vae_skip.weight"]
            a = a + 2 * (B.reshape(B.shape[0], -1) @ A.reshape(A.shape[0], -1)).reshape(a.shape)
        W["vae." + n] = a
    for k, a in mx.load(str(folder / "unet/diffusion_pytorch_model.safetensors")).items(): W["unet." + k] = a
    for k, a in W.items(): W[k] = (a.transpose(0, 2, 3, 1) if a.ndim == 4 else a).astype(mx.float16)
    part = out.with_name("part-" + out.name); mx.save_safetensors(str(part), W); part.rename(out)


class Polisher:
    def __init__(self, path, prompt=None):
        self.w = mx.load(str(path)); self.c = mx.array(np.load(prompt or Path(__file__).parent / "polish.npy")).astype(mx.float16)
        a = float(np.cumprod(1 - np.linspace(.00085 ** .5, .012 ** .5, 1000) ** 2)[T]); self.a = a
        f = T * np.exp(-np.log(10000) * np.arange(160) / 160); t = mx.array(np.concatenate([np.cos(f), np.sin(f)])[None], mx.float16)
        self.t = self.lin("unet.time_embedding.linear_2", nn.silu(self.lin("unet.time_embedding.linear_1", t)))

    def lin(self, n, x):
        x = x @ self.w[n + ".weight"].T; return x + self.w[n + ".bias"] if n + ".bias" in self.w else x

    def conv(self, n, x, stride=1, pad=None):
        k = self.w[n + ".weight"]; x = mx.conv2d(x, k, stride, k.shape[1] // 2 if pad is None else pad); return x + self.w[n + ".bias"] if n + ".bias" in self.w else x

    def gn(self, n, x, eps):
        s = x.shape; y = x.reshape(s[0], -1, 32, s[-1] // 32).transpose(0, 2, 1, 3).reshape(s[0], 32, -1)
        y = mx.fast.layer_norm(y, None, None, eps).reshape(s[0], 32, -1, s[-1] // 32).transpose(0, 2, 1, 3).reshape(s); return y * self.w[n + ".weight"] + self.w[n + ".bias"]

    def ln(self, n, x): return mx.fast.layer_norm(x, self.w[n + ".weight"], self.w[n + ".bias"], 1e-5)

    def res(self, n, x, eps, t=None):
        h = self.conv(n + ".conv1", nn.silu(self.gn(n + ".norm1", x, eps)))
        if t is not None: h = h + self.lin(n + ".time_emb_proj", nn.silu(t))[:, None, None]
        h = self.conv(n + ".conv2", nn.silu(self.gn(n + ".norm2", h, eps))); return h + (self.conv(n + ".conv_shortcut", x) if n + ".conv_shortcut.weight" in self.w else x)

    def att(self, n, x, c, heads):
        q, k, v = self.lin(n + ".to_q", x), self.lin(n + ".to_k", c), self.lin(n + ".to_v", c); f = lambda a: a.reshape(a.shape[0], a.shape[1], heads, -1).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(f(q), f(k), f(v), scale=(q.shape[-1] / heads) ** -.5); return self.lin(n + ".to_out.0", o.transpose(0, 2, 1, 3).reshape(q.shape))

    def block(self, n, x, heads):
        s = x.shape; h = self.lin(n + ".proj_in", self.gn(n + ".norm", x, 1e-6).reshape(s[0], -1, s[-1])); b = n + ".transformer_blocks.0"
        y = self.ln(b + ".norm1", h); h = h + self.att(b + ".attn1", y, y, heads); h = h + self.att(b + ".attn2", self.ln(b + ".norm2", h), self.c, heads)
        y, g = mx.split(self.lin(b + ".ff.net.0.proj", self.ln(b + ".norm3", h)), 2, -1); h = h + self.lin(b + ".ff.net.2", y * nn.gelu(g)); return x + self.lin(n + ".proj_out", h).reshape(s)

    def grow(self, n, x): return self.conv(n + ".upsamplers.0.conv", mx.repeat(mx.repeat(x, 2, 1), 2, 2))

    def mid(self, n, x):
        x = self.res(n + ".resnets.0", x, 1e-6); a = n + ".attentions.0"; s = x.shape; y = self.gn(a + ".group_norm", x, 1e-6).reshape(s[0], -1, s[-1]); return self.res(n + ".resnets.1", x + self.att(a, y, y, 1).reshape(s), 1e-6)

    def encode(self, x):
        n = "vae.encoder"; x = self.conv(n + ".conv_in", x); kept = []
        for i in range(4):
            kept.append(x)
            for j in range(2): x = self.res(f"{n}.down_blocks.{i}.resnets.{j}", x, 1e-6)
            if i < 3: x = self.conv(f"{n}.down_blocks.{i}.downsamplers.0.conv", mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]), 2, 0)
            mx.eval(x)
        x = self.conv(n + ".conv_out", nn.silu(self.gn(n + ".conv_norm_out", self.mid(n + ".mid_block", x), 1e-6))); return self.conv("vae.quant_conv", x)[..., :4] * SCALE, kept

    def decode(self, z, kept):
        n = "vae.decoder"; x = self.mid(n + ".mid_block", self.conv(n + ".conv_in", self.conv("vae.post_quant_conv", z / SCALE)))
        for i in range(4):
            x = x + self.conv(f"{n}.skip_conv_{i + 1}", kept.pop())
            for j in range(3): x = self.res(f"{n}.up_blocks.{i}.resnets.{j}", x, 1e-6)
            if i < 3: x = self.grow(f"{n}.up_blocks.{i}", x)
            mx.eval(x)
        return self.conv(n + ".conv_out", nn.silu(self.gn(n + ".conv_norm_out", x, 1e-6)))

    def unet(self, z):
        u, t, H = "unet", self.t, (5, 10, 20, 20); x = self.conv(u + ".conv_in", z); past = [x]
        for i in range(4):
            for j in range(2):
                x = self.res(f"{u}.down_blocks.{i}.resnets.{j}", x, 1e-5, t)
                if i < 3: x = self.block(f"{u}.down_blocks.{i}.attentions.{j}", x, H[i])
                past.append(x)
            if i < 3: x = self.conv(f"{u}.down_blocks.{i}.downsamplers.0.conv", x, 2); past.append(x)
        m = u + ".mid_block"; x = self.res(m + ".resnets.1", self.block(m + ".attentions.0", self.res(m + ".resnets.0", x, 1e-5, t), 20), 1e-5, t); mx.eval(x)
        for i in range(4):
            for j in range(3):
                x = self.res(f"{u}.up_blocks.{i}.resnets.{j}", mx.concatenate([x, past.pop()], -1), 1e-5, t)
                if i > 0: x = self.block(f"{u}.up_blocks.{i}.attentions.{j}", x, H[3 - i])
            if i < 3: x = self.grow(f"{u}.up_blocks.{i}", x)
            mx.eval(x)
        return self.conv(u + ".conv_out", nn.silu(self.gn(u + ".conv_norm_out", x, 1e-5)))

    def __call__(self, rgb):
        """rgb: uint8 picture whose sides are multiples of 64."""
        x = mx.array(rgb[None].astype(np.float32) / 127.5 - 1).astype(mx.float16); z, kept = self.encode(x); e = self.unet(z).astype(mx.float32)
        z = ((z.astype(mx.float32) - (1 - self.a) ** .5 * e) / self.a ** .5).astype(mx.float16); mx.eval(z); y = self.decode(z, kept)
        y = np.array(mx.round((mx.clip(y[0].astype(mx.float32), -1, 1) + 1) * 127.5).astype(mx.uint8)); mx.clear_cache(); return y
