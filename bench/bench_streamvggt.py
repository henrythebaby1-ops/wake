"""StreamVGGT on Apple GPU (PyTorch MPS, fp16). Python env needs torch, einops, safetensors.
python bench_streamvggt.py <StreamVGGT repo> <model.safetensors> <frames dir> [step] [n] [width height]"""
import sys, time, types, glob, json
repo, weights, frames = sys.argv[1:4]; step, n = int(sys.argv[4]), int(sys.argv[5]); W, H = int(sys.argv[6]), int(sys.argv[7])
sys.path.insert(0, repo + "/src")
# The repo imports transformers only for a dict-like base class
t = types.ModuleType("transformers"); fu = types.ModuleType("transformers.file_utils"); fu.ModelOutput = dict
sys.modules["transformers"] = t; sys.modules["transformers.file_utils"] = fu
import torch, numpy as np
from PIL import Image
from safetensors import safe_open
torch.double = torch.float32   # Metal has no float64
from streamvggt.models.streamvggt import StreamVGGT
from streamvggt.heads.dpt_head import DPTHead
_pe = DPTHead._apply_pos_embed
DPTHead._apply_pos_embed = lambda self, x, *a, **k: _pe(self, x, *a, **k).to(x.dtype)   # keep fp16
dev, dt = torch.device("mps"), torch.float16
t0 = time.time()
_ls = torch.linspace; torch.linspace = lambda *a, **k: _ls(*a, **{**k, "device": "cpu"})
with torch.device("meta"): m = StreamVGGT()
torch.linspace = _ls
m.track_head = None; m.point_head = None      # not needed: depth + camera give the same world
own = dict(m.named_parameters()) | dict(m.named_buffers()); sd = {}
with safe_open(weights, "pt") as f:
    for k in f.keys():
        if k in own: sd[k] = f.get_tensor(k).to(dt).to(dev)
m.load_state_dict(sd, strict=False, assign=True)
a = m.aggregator
a._resnet_mean = torch.tensor([.485, .456, .406], device=dev, dtype=dt).view(1, 1, 3, 1, 1); a._resnet_std = torch.tensor([.229, .224, .225], device=dev, dtype=dt).view(1, 1, 3, 1, 1)
print("missing", [k for k, v in list(m.named_parameters()) + list(m.named_buffers()) if v.is_meta], f"load {time.time()-t0:.0f}s weights {torch.mps.current_allocated_memory()/1e9:.2f} GB", flush=True)
kv, kc = [None] * a.depth, [None] * m.camera_head.trunk_depth; poses = []; depths = []; start = time.time()
files = sorted(glob.glob(frames + "/*.jpg"))[::step][:n]
with torch.inference_mode():
    for i, p in enumerate(files):
        x = torch.from_numpy(np.asarray(Image.open(p).resize((W, H), Image.LANCZOS)).copy()).to(dev, dt).permute(2, 0, 1)[None, None] / 255
        t = time.perf_counter()
        tok, ps, kv = a(x, past_key_values=kv, use_cache=True, past_frame_idx=i)
        pe, kc = m.camera_head(tok, past_key_values_camera=kc, use_cache=True)
        d, c = m.depth_head(tok, images=x, patch_start_idx=ps)
        poses.append(pe[-1][0, 0].float().cpu().numpy()); z = d[0, 0, ..., 0].float().cpu().numpy(); ms = (time.perf_counter() - t) * 1e3
        print(json.dumps(dict(frame=i, ms=round(ms), alloc_gb=round(torch.mps.current_allocated_memory()/1e9, 2), driver_gb=round(torch.mps.driver_allocated_memory()/1e9, 2), nan=bool(np.isnan(z).any()), depth=round(float(np.median(z)), 3), t=np.round(poses[-1][:3], 2).tolist())), flush=True)
        if torch.mps.driver_allocated_memory() > 11e9 or time.time() - start > 75: print("stopping: memory/time budget"); break
