"""Local MLX models: DuneMASt3R small/base and full MASt3R ViT-L.

The published mlx-mast3r packages pair the DuneMASt3R decoders with the 336 px DUNE
encoders. The decoders were fine-tuned on other encoder checkpoints, and "base" yields
noise with the published one. We load the matching encoders instead (see README).
"""
import contextlib
import io
import os
import shutil
import threading
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

CACHE = Path.home() / ".cache" / "mlx-mast3r"
HF = "Aedelon/dunemast3r-models-fp16"
PAPER_URL = "https://download.europe.naverlabs.com/dune/dune_vitbase14_448_paper.pth"

# long side, short side in pixels, patch size
TUNE = "wake-small-1.safetensors"
MODELS = {
    # Wake's own tiers. "Fine-tuned" ones start from DuneMASt3R and were trained further on real rooms with measured depth
    "dozing": dict(label="Dozing", net="small", size=(280, 210), patch=14, tuned=TUNE, note="Quickest updates, less detail."),
    "wake": dict(label="Wake", net="small", size=(336, 252), patch=14, tuned=TUNE, note="Best balance for walking."),
    "lucid": dict(label="Lucid", net="small", size=(448, 336), patch=14, tuned=TUNE, note="Finer detail, about half the speed."),
    "dreaming": dict(label="Dreaming", net="base", size=(448, 336), patch=14, tuned="wake-base-1.safetensors", note="Steadier shapes, about half the speed."),
    "sleepwalk": dict(label="Sleepwalk (beta)", net="small", size=(336, 252), patch=14, tuned="wake-small-3.safetensors", note="Trained on corridors and places full of gaps."),
    "null": dict(label="Null", net="full", size=(512, 384), patch=16, tuned="wake-full-1.safetensors", note="The most exact, and the slowest. Move slowly."),
    # the published models they come from
    "fast": dict(label="Fast", net="small", size=(280, 210), patch=14),
    "small": dict(label="Small", net="small", size=(336, 252), patch=14, note="Before fine-tuning. Still the most exact in long corridors."),
    "smallhd": dict(label="Small HD", net="small", size=(448, 336), patch=14),
    "base": dict(label="Base", net="base", size=(448, 336), patch=14),
    "full": dict(label="Full MASt3R", net="full", size=(512, 384), patch=16),
}


def _hf(repo, name, local_dir):
    path = Path(local_dir) / name
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, name, local_dir=local_dir)
    return path


def _paper_encoder():
    """Official encoder for the base decoder, converted from .pth without needing PyTorch."""
    out = CACHE / "dune_vit_base_448_paper" / "encoder.safetensors"
    if out.exists():
        return out
    from safetensors.numpy import save_file

    from .pth import load_pth
    out.parent.mkdir(parents=True, exist_ok=True)
    pth = out.parent / "source.pth"
    if not pth.exists():
        print("Downloading the encoder that matches the base decoder (440 MB)…")
        tmp = pth.with_suffix(".part")
        with urllib.request.urlopen(PAPER_URL) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.rename(pth)
    state = load_pth(pth)
    state = state.get("model", state)
    enc = {k: np.ascontiguousarray(v).astype(np.float16) for k, v in state.items() if k.startswith("encoder.")}
    save_file(enc, str(out))
    pth.unlink()
    return out


TUNED = "https://github.com/henrythebaby1-ops/wake/releases/download/models-1/"


def _tuned(name):
    """Wake's own fine-tuning: only what changed, as thin factors and new output heads."""
    path = CACHE / "wake-tuned" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".part")
        with urllib.request.urlopen(TUNED + name, timeout=60) as r, open(tmp, "wb") as f: shutil.copyfileobj(r, f, 1 << 20)
        tmp.rename(path)
    return path


def tune(decoder, path):
    """Add a fine-tuning on top of the published weights."""
    from mlx.utils import tree_flatten
    d = mx.load(str(path)); have = dict(tree_flatten(decoder.parameters())); new = []
    for k, v in d.items():
        if k.endswith(":a"): w = have[k[:-2]]; new.append((k[:-2], (w.astype(mx.float32) + v.astype(mx.float32) @ d[k[:-1] + "b"].astype(mx.float32)).astype(w.dtype)))
        elif not k.endswith(":b"): new.append((k, v.astype(have[k].dtype)))
    decoder.load_weights(new, strict=False); mx.eval(decoder.parameters())


def weights_for(net):
    if net == "full":
        return (_hf("Aedelon/mast3r-vit-large-fp16", "unified.safetensors", CACHE / "mast3r_vit_large"),)
    dec = _hf(HF, f"dune_vit_{net}_336/decoder.safetensors", CACHE)
    enc = _paper_encoder() if net == "base" else _hf(HF, "dune_vit_small_448/encoder.safetensors", CACHE)
    return enc, dec


class Model:
    """encode() a frame once, decode() it against any keyframe."""

    def __init__(self, key, portrait=False, weights=None):
        spec = MODELS[key]
        self.key, self.net, self.patch, self.size = key, spec["net"], spec["patch"], spec["size"]
        self.lock = threading.Lock(); self.e = None; self.orient(portrait)
        paths = weights or weights_for(self.net)
        with contextlib.redirect_stdout(io.StringIO()):
            if self.net == "full":
                from mlx_mast3r.decoders.mast3r import Mast3rDecoderEngine
                self.e = Mast3rDecoderEngine(resolution=512, precision="fp16", compile=False)
            else:
                from mlx_mast3r.decoders.dunemast3r import DuneMast3rDecoderEngine
                self.e = DuneMast3rDecoderEngine(self.net, 336, "fp16", compile=False)
            self.e.load(*paths)
        if spec.get("tuned"): tune(self.e.decoder, _tuned(spec["tuned"]))
        mx.set_cache_limit(int(1.5e9))

    def orient(self, portrait):
        long, short = self.size
        with self.lock:
            self.portrait = portrait
            self.w, self.h = (short, long) if portrait else (long, short)
            self.grid = (self.h // self.patch, self.w // self.patch)
            if self.e is not None: self.e.decoder._rope_cos = None      # position tables depend on the shape

    def encode(self, rgb):
        assert rgb.shape[:2] == (self.h, self.w), rgb.shape
        with self.lock:
            return self.e.encode_image(rgb)

    def decode(self, fa, fb):
        """Points of both views in camera A's frame, plus confidences (float32 numpy)."""
        with self.lock:
            a, b = self.e.decoder(fa, fb, self.grid, self.grid)
            out = [a["pts3d"], a["conf"], b["pts3d"], b["conf"]]
            mx.eval(out)
            pa, ca, pb, cb = [np.array(x[0].astype(mx.float32)) for x in out]
        return pa, ca.reshape(self.h, self.w), pb, cb.reshape(self.h, self.w)
