"""Convert DuneMASt3R small to ONNX graphs that run in a browser on WebGPU.

    uv run --no-project --with onnx --with safetensors --with numpy tools/export_web_model.py out_dir [bits] [small|base] [tuning.safetensors]

Writes encoder and decoder graphs for both orientations plus shared weights, cut into parts
small enough for static hosting. Linear layers are stored in 4 or 8 bits (16 = no quantisation).
The weights stay under their authors' licence: CC BY-NC-SA 4.0, non-commercial.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as oh
from safetensors import safe_open

CACHE = Path.home() / ".cache/mlx-mast3r"
PART = 45_000_000
PAIRS = {"small": ("dune_vit_small_448/encoder.safetensors", "dune_vit_small_336/decoder.safetensors"), "base": ("dune_vit_base_448_paper/encoder.safetensors", "dune_vit_base_336/decoder.safetensors")}
F16 = TP.FLOAT16


class Store:
    """All weights in one stream, shared by every graph."""

    def __init__(self): self.buf, self.at, self.pos = [], {}, 0

    def add(self, name, a):
        if name not in self.at:
            a = np.ascontiguousarray(a); pad = -self.pos % 64
            self.buf.append(bytes(pad)); self.pos += pad
            self.at[name] = (self.pos, a.nbytes, a.dtype, a.shape); self.buf.append(a.tobytes()); self.pos += a.nbytes
        return self.at[name]


class Graph:
    def __init__(self, store, get, bits):
        self.s, self.get, self.bits, self.nodes, self.init, self.n, self.have = store, get, bits, [], [], 0, set()

    def op(self, kind, *ins, domain="", outs=1, **attrs):
        self.n += 1; names = [f"t{self.n}_{i}" for i in range(outs)]
        self.nodes.append(oh.make_node(kind, list(ins), names, f"{kind}_{self.n}", domain=domain, **attrs))
        return names[0] if outs == 1 else names

    def const(self, name, a):
        """Small tensors live in the graph file itself."""
        if name not in self.have: self.have.add(name); self.init.append(onnx.numpy_helper.from_array(np.asarray(a), name))
        return name

    def ext(self, name, a=None):
        if name in self.have: return name
        self.have.add(name)
        a = self.get(name).astype(np.float16) if a is None else a
        if a.nbytes < 1024: self.have.discard(name); self.s.add(name, a); return self.const(name, a)
        off, size, dt, shape = self.s.add(name, a)
        t = TP(); t.name = name; t.data_type = oh.np_dtype_to_tensor_dtype(dt); t.dims.extend(shape); t.data_location = TP.EXTERNAL
        for k, v in (("location", "weights.bin"), ("offset", off), ("length", size)): e = t.external_data.add(); e.key, e.value = k, str(v)
        self.init.append(t); return name

    def shape(self, *d): return self.const("shape_" + "_".join(map(str, d)).replace("-", "m"), np.array(d, np.int64))

    # layers -----------------------------------------------------------
    def linear(self, x, name, w=None, b=None):
        w = self.get(name + ".weight") if w is None else w; b = self.get(name + ".bias") if b is None else b
        out, inp = w.shape
        bits = min(self.bits + 4, 8) if self.bits < 16 and name.startswith("encoder.") else self.bits     # the small encoder needs the finer steps
        if bits < 16:
            q, s = quantise(w.astype(np.float32), bits)
            y = self.op("MatMulNBits", x, self.ext(name + ".q", q), self.ext(name + ".s", s), domain="com.microsoft", K=inp, N=out, bits=bits, block_size=32)
        else: y = self.op("MatMul", x, self.ext(name + ".wt", w.T.astype(np.float16)))
        return self.op("Add", y, self.ext(name + ".b", b.astype(np.float16)))

    def norm(self, x, name): return self.op("LayerNormalization", x, self.ext(name + ".weight"), self.ext(name + ".bias"), axis=-1, epsilon=1e-6)

    def conv(self, x, name, k, stride=1, bias=True):
        ins = [x, self.ext(name + ".weight")] + ([self.ext(name + ".bias")] if bias else [])
        return self.op("Conv", *ins, kernel_shape=[k, k], strides=[stride] * 2, pads=[k // 2 if stride < k else 0] * 4)

    def up(self, x, name, k): return self.op("ConvTranspose", x, self.ext(name + ".weight"), self.ext(name + ".bias"), kernel_shape=[k, k], strides=[k, k], pads=[0] * 4)

    def resize(self, x, c, h, w):
        return self.op("Resize", x, "", "", self.shape(1, c, h, w), mode="linear", coordinate_transformation_mode="align_corners")

    def mlp(self, x, name): return self.linear(self.op("Gelu", self.linear(x, name + ".fc1")), name + ".fc2")

    def attend(self, q, k, v, heads): return self.op("MultiHeadAttention", q, k, v, domain="com.microsoft", num_heads=heads)


def quantise(w, bits, block=32):
    """Symmetric blocks of 32 along the input dimension, in the layout MatMulNBits expects."""
    n, k = w.shape; nb = -(-k // block); mid = 1 << (bits - 1)
    a = np.zeros((n, nb * block), np.float32); a[:, :k] = w; a = a.reshape(n, nb, block)
    i = np.abs(a).argmax(-1, keepdims=True); peak = np.take_along_axis(a, i, -1)
    s = peak / -mid; s[s == 0] = 1e-6                                       # the largest value maps exactly to the end of the range
    s = s.astype(np.float16).astype(np.float32); s[s == 0] = 1e-6
    q = np.clip(np.round(a / s) + mid, 0, 2 * mid - 1).astype(np.uint8)
    if bits == 4: q = q[..., 0::2] | (q[..., 1::2] << 4)
    return q, s[..., 0].astype(np.float16)


def positions(pe, H, W):
    """Bilinear with aligned corners, like the Mac version."""
    n = int(round((pe.shape[1] - 1) ** .5)); g = pe[0, 1:].reshape(n, n, -1).astype(np.float64)
    y, x = np.linspace(0, n - 1, H), np.linspace(0, n - 1, W); y0, x0 = np.minimum(y.astype(int), n - 2), np.minimum(x.astype(int), n - 2)
    fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    p = (g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx) * (1 - fy) + (g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx) * fy
    return np.concatenate([pe[0, :1], p.reshape(H * W, -1)])[None].astype(np.float16)


def encoder(g, H, W):
    N, D = H * W, g.get("encoder.cls_token").shape[-1]
    x = g.op("Cast", "image", to=F16)
    x = g.conv(x, "encoder.patch_embed.proj", 14, 14)
    x = g.op("Transpose", g.op("Reshape", x, g.shape(1, D, N)), perm=[0, 2, 1])
    x = g.op("Add", g.op("Concat", g.ext("cls", g.get("encoder.cls_token").astype(np.float16)), x, axis=1), g.ext(f"pos_{H}_{W}", positions(g.get("encoder.pos_embed"), H, W)))
    for i in range(12):
        p = f"encoder.blocks.0.{i}."
        q, k, v = g.op("Split", g.linear(g.norm(x, p + "norm1"), p + "attn.qkv"), outs=3, axis=-1, num_outputs=3)
        x = g.op("Add", x, g.op("Mul", g.linear(g.attend(q, k, v, D // 64), p + "attn.proj"), g.ext(p + "ls1.gamma")))
        x = g.op("Add", x, g.op("Mul", g.mlp(g.norm(x, p + "norm2"), p + "mlp"), g.ext(p + "ls2.gamma")))
    x = g.op("Slice", x, g.shape(1), g.const("end", np.array([N + 1], np.int64)), g.const("axis1", np.array([1], np.int64)))
    return [g.op("Cast", g.norm(x, "mast3r.enc_norm"), to=TP.FLOAT)]


def decoder(g, H, W):
    N, D = H * W, 768
    # rotary positions: 32 dims for the row, 32 for the column; the pair swap is a gather, its sign sits in the sine table
    f = 1 / 100 ** (np.arange(0, 32, 2) / 32); yy, xx = [a.ravel() for a in np.mgrid[:H, :W]]
    ang = np.concatenate([np.outer(yy, np.r_[f, f]), np.outer(xx, np.r_[f, f])], 1)
    sign = np.tile(np.repeat([-1, 1], 16), 2); perm = np.r_[16:32, 0:16, 48:64, 32:48]
    cos, sin = g.ext(f"cos_{H}_{W}", np.cos(ang)[None, :, None].astype(np.float16)), g.ext(f"sin_{H}_{W}", (np.sin(ang) * sign)[None, :, None].astype(np.float16))

    def rope(x):
        x = g.op("Reshape", x, g.shape(1, N, 12, 64))
        x = g.op("Add", g.op("Mul", x, cos), g.op("Mul", g.op("Gather", x, g.const("perm", perm.astype(np.int64)), axis=3), sin))
        return g.op("Reshape", x, g.shape(1, N, D))

    def block(x, y, p):
        q, k, v = g.op("Split", g.linear(g.norm(x, p + "norm1"), p + "attn.qkv"), outs=3, axis=-1, num_outputs=3)
        x = g.op("Add", x, g.linear(g.attend(rope(q), rope(k), v, 12), p + "attn.proj"))
        c, y = p + "cross_attn.", g.norm(y, p + "norm_y")
        q, k, v = g.linear(g.norm(x, p + "norm2"), c + "projq"), g.linear(y, c + "projk"), g.linear(y, c + "projv")
        x = g.op("Add", x, g.linear(g.attend(rope(q), rope(k), v, 12), c + "proj"))
        return g.op("Add", x, g.mlp(g.norm(x, p + "norm3"), p + "mlp"))

    fa, fb = g.op("Cast", "a", to=F16), g.op("Cast", "b", to=F16)
    a, b = g.linear(fa, "mast3r.decoder_embed"), g.linear(fb, "mast3r.decoder_embed"); ha, hb = [fa], [fb]
    for i in range(12):
        a, b = block(a, b, f"mast3r.dec_blocks.{i}."), block(b, a, f"mast3r.dec_blocks2.{i}.")
        if i + 1 in (6, 9): ha.append(a); hb.append(b)
    ha.append(g.norm(a, "mast3r.dec_norm")); hb.append(g.norm(b, "mast3r.dec_norm"))

    def head(feats, p):
        d = p + "dpt."; sizes = [(4 * H, 4 * W), (2 * H, 2 * W), (H, W), ((H + 1) // 2, (W + 1) // 2)]
        ls = [g.conv(g.op("Reshape", g.op("Transpose", f, perm=[0, 2, 1]), g.shape(1, c, H, W)), f"{d}act_postprocess.{i}.0", 1) for i, (f, c) in enumerate(zip(feats, (g.get("encoder.cls_token").shape[-1], D, D, D)))]
        ls[0], ls[1], ls[3] = g.up(ls[0], d + "act_postprocess.0.1", 4), g.up(ls[1], d + "act_postprocess.1.1", 2), g.conv(ls[3], d + "act_postprocess.3.1", 3, 2)
        ls = [g.conv(x, f"{d}scratch.layer{i + 1}_rn", 3, bias=False) for i, x in enumerate(ls)]

        def unit(x, n): return g.op("Add", g.conv(g.op("Relu", g.conv(g.op("Relu", x), n + ".conv1", 3)), n + ".conv2", 3), x)
        x = None
        for i in (3, 2, 1, 0):
            r = f"{d}scratch.refinenet{i + 1}."
            x = ls[i] if x is None else g.op("Add", x, unit(ls[i], r + "resConfUnit1"))
            h, w = sizes[i]; x = g.resize(unit(x, r + "resConfUnit2"), 256, 2 * h, 2 * w)
            if i == 3 and (2 * h, 2 * w) != (H, W): x = g.op("Slice", x, g.shape(0, 0), g.const("crop", np.array([H, W], np.int64)), g.const("axes23", np.array([2, 3], np.int64)))
            x = g.conv(x, r + "out_conv", 1)
        x = g.resize(g.conv(x, d + "head.0", 3), 128, 16 * H, 16 * W)
        x = g.conv(g.op("Relu", g.conv(x, d + "head.2", 3)), d + "head.4", 1)
        return g.op("Cast", g.resize(x, 4, 14 * H, 14 * W), to=TP.FLOAT)
    return [head(ha, "mast3r.downstream_head1."), head(hb, "mast3r.downstream_head2.")]


def mac_name(k):
    """Where a published weight lives in the Mac version: name, half of a merged layer, order of its axes."""
    import re
    if k in ("norm.weight", "norm.bias"): return "enc_norm_" + k[5:], None, None
    k = k.removeprefix("mast3r.")
    m = re.match(r"(dec_blocks2?\.\d+)\.(.+)\.(weight|bias)$", k)
    if m:
        block, part, kind = m.groups()
        if part.startswith("norm"): return f"{block}.{part}_{kind}", None, None
        half = {"cross_attn.projk": 0, "cross_attn.projv": 1}.get(part)
        part = {"attn.qkv": "self_attn.qkv", "attn.proj": "self_attn.proj", "cross_attn.projq": "cross_attn.q", "cross_attn.projk": "cross_attn.kv", "cross_attn.projv": "cross_attn.kv"}.get(part, part)
        return f"{block}.{part}.{kind}", half, None
    m = re.match(r"downstream_head(\d)\.dpt\.(.+)\.(weight|bias)$", k)
    if m:
        head, part, kind = m.groups(); up = part in ("act_postprocess.0.1", "act_postprocess.1.1")
        part = {"act_postprocess.0.1": "act_postprocess_0_up", "act_postprocess.1.1": "act_postprocess_1_up", "act_postprocess.3.1": "act_postprocess_3_down", "head.0": "head_conv1", "head.2": "head_conv2", "head.4": "head_conv3"}.get(part, part)
        part = re.sub(r"^act_postprocess\.(\d)\.0$", r"act_postprocess_\1_conv", part).removeprefix("scratch.")
        return f"head{head}.{part}.{kind}", None, (3, 0, 1, 2) if up and kind == "weight" else (0, 3, 1, 2)
    return re.sub(r"^dec_norm\.", "dec_norm_", k), None, None


def tuned(get, path):
    """The published weights with a fine-tuning from wake/model.py's `tune` on top."""
    f = safe_open(str(path), "numpy"); have = set(f.keys()); used = set()

    def read(k):
        w = get(k); name, half, axes = mac_name(k)
        if name not in have and name + ":a" not in have: return w
        used.add(name); low = name not in have
        d = f.get_tensor(name + ":a").astype(np.float32) @ f.get_tensor(name + ":b").astype(np.float32) if low else f.get_tensor(name).astype(np.float32)
        if half is not None: d = np.split(d, 2)[half]
        if axes and d.ndim == 4: d = d.transpose(axes)
        assert d.shape == w.shape, (k, d.shape, w.shape)
        return (w.astype(np.float32) + d if low else d).astype(w.dtype)
    read.used, read.have = used, {k.split(":")[0] for k in have}
    return read


def main():
    out, bits = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4; size = sys.argv[3] if len(sys.argv) > 3 else "small"
    out.mkdir(parents=True, exist_ok=True); store = Store()
    files = [safe_open(str(CACHE / p), "numpy") for p in PAIRS[size]]
    where = {k: f for f in files for k in f.keys()}; get = tuned(lambda k: where[k].get_tensor(k), sys.argv[4]) if len(sys.argv) > 4 else (lambda k: where[k].get_tensor(k)); E = where["encoder.cls_token"].get_tensor("encoder.cls_token").shape[-1]
    for H, W, tag in ((24, 18, "portrait"), (18, 24, "landscape")):
        for name, build, ins, outs in (
                ("encoder", encoder, [("image", (1, 3, 14 * H, 14 * W))], [("feat", (1, H * W, E))]),
                ("decoder", decoder, [("a", (1, H * W, E)), ("b", (1, H * W, E))], [("pa", (1, 4, 14 * H, 14 * W)), ("pb", (1, 4, 14 * H, 14 * W))])):
            g = Graph(store, get, bits); res = build(g, H, W)
            for r, (o, _) in zip(res, outs): g.nodes.append(oh.make_node("Identity", [r], [o]))
            info = [[oh.make_tensor_value_info(n, TP.FLOAT, s) for n, s in v] for v in (ins, outs)]
            m = oh.make_model(oh.make_graph(g.nodes, name, *info, g.init), opset_imports=[oh.make_opsetid("", 20), oh.make_opsetid("com.microsoft", 1)], ir_version=9)
            (out / f"{name}-{tag}.onnx").write_bytes(m.SerializeToString())
    for H, W in ((20, 15), (15, 20), (16, 12), (12, 16), (28, 21), (21, 28), (32, 24), (24, 32)):          # smaller pictures for slower computers
        store.add(f"pos_{H}_{W}", positions(where["encoder.pos_embed"].get_tensor("encoder.pos_embed"), H, W))
    data = b"".join(store.buf); parts = []
    for f in out.glob("weights.*"): f.unlink()
    for i in range(0, len(data), PART): parts.append(f"weights.{i // PART:02d}"); (out / parts[-1]).write_bytes(data[i:i + PART])
    index = {k: [at, n, np.dtype(d).name, list(s)] for k, (at, n, d, s) in store.at.items()}
    at, n, kind, _ = index["encoder.patch_embed.proj.weight"]; index["encoder.patch_embed.proj.flat"] = [at, n, kind, [E, 588, 1, 1]]
    import hashlib
    sizes = [min(PART, len(data) - i) for i in range(0, len(data), PART)]; version = hashlib.sha256(data).hexdigest()[:12]
    (out / "model.json").write_text(json.dumps(dict(bits=bits, version=version, bytes=len(data), parts=parts, sizes=sizes, index=index)))
    print(f"{bits} bits: {len(data) / 1e6:.0f} MB in {len(parts)} parts")


if __name__ == "__main__": main()
