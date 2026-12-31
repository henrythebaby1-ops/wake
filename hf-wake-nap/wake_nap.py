"""Wake Nap: a small add-on that fine-tunes DuneMASt3R small for phone video of rooms.

    pip install mlx numpy opencv-python huggingface_hub git+https://github.com/Aedelon/mlx-mast3r
    python wake_nap.py photo1.jpg photo2.jpg room.ply

Two photos of the same place in, one coloured 3D point cloud out. Needs a Mac with Apple silicon.
"""
import sys
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten
from mlx_mast3r.decoders.dunemast3r import DuneMast3rDecoderEngine

BASE = "Aedelon/dunemast3r-models-fp16"
SIZE = (336, 252)                                       # width, height; swapped for upright photos


def load(folder=Path(__file__).parent):
    """The original model with Wake Nap added on top."""
    e = DuneMast3rDecoderEngine("small", 336, "fp16", compile=False)
    e.load(hf_hub_download(BASE, "dune_vit_small_448/encoder.safetensors"), hf_hub_download(BASE, "dune_vit_small_336/decoder.safetensors"))
    add = {}
    for f in sorted(Path(folder).glob("wake-nap-*.safetensors")): add.update(mx.load(str(f)))
    have, new = dict(tree_flatten(e.decoder.parameters())), []
    for k, v in add.items():
        name, kind = k.rsplit(":", 1)
        if kind == "b": continue
        change = v.astype(mx.float32) if kind == "d" else v.astype(mx.float32) @ add[name + ":b"].astype(mx.float32)
        w = have[name]; new.append((name, (w.astype(mx.float32) + change.reshape(w.shape)).astype(w.dtype)))
    e.decoder.load_weights(new, strict=False); mx.eval(e.decoder.parameters())
    return e


def points(e, a, b):
    """a, b: RGB photos of the same size. Returns each photo's points in the first camera's space, and how sure the model is."""
    h, w = a.shape[:2]; grid = (h // 14, w // 14); e.decoder._rope_cos = None
    x, y = e.decoder(e.encode_image(a), e.encode_image(b), grid, grid)
    return [np.array(v.astype(mx.float32)).reshape(h, w, -1) for v in (x["pts3d"], x["conf"], y["pts3d"], y["conf"])]


def read(path):
    im = cv2.imread(path); assert im is not None, f"Can't read {path}"
    size = SIZE if im.shape[1] >= im.shape[0] else SIZE[::-1]
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA)[..., ::-1].copy()


if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    a, b = read(sys.argv[1]), read(sys.argv[2])
    if a.shape != b.shape: sys.exit("Take both photos the same way up.")
    pa, ca, pb, cb = points(load(), a, b)
    P, C, S = np.concatenate([pa.reshape(-1, 3), pb.reshape(-1, 3)]), np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)]), np.concatenate([ca.ravel(), cb.ravel()])
    keep = S > np.percentile(S, 15); P, C = P[keep], C[keep]
    out = np.empty(len(P), [("p", "<f4", 3), ("c", "u1", 3)]); out["p"], out["c"] = P * [1, -1, -1], C
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n" + "".join(f"property float {k}\n" for k in "xyz") + "".join(f"property uchar {k}\n" for k in ("red", "green", "blue")) + "end_header\n"
    Path(sys.argv[3]).write_bytes(head.encode() + out.tobytes()); print(f"{len(P)} points written to {sys.argv[3]}")
