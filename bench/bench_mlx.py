"""Benchmark one model/size on this Mac: python bench/bench_mlx.py small 336 252 img1 img2
Reports the cost that matters live: 1 new-frame encode + 1 decode against a cached keyframe."""
import sys, time, json, contextlib, io
import numpy as np, mlx.core as mx, psutil
from PIL import Image
name, W, H, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
from mlx_mast3r import DuneMast3r, Mast3rFull
def load(p):
    im = Image.open(p).convert("RGB"); r = max(W/im.width, H/im.height)
    im = im.resize((round(im.width*r), round(im.height*r)), Image.LANCZOS)
    x, y = (im.width-W)//2, (im.height-H)//2
    return np.asarray(im.crop((x, y, x+W, y+H)))
with contextlib.redirect_stdout(io.StringIO()):
    m = Mast3rFull.from_pretrained(512) if name == "full" else DuneMast3r.from_pretrained(name, 336)
e = m.engine
i1, i2 = load(a), load(b); ps = 16 if name == "full" else 14
def enc(i): return e.encode_image(i)
def dec(f, g):
    o = e.decoder(f, g, (H//ps, W//ps), (H//ps, W//ps))
    mx.eval([o[0][k] for k in ("pts3d", "conf")], [o[1][k] for k in ("pts3d", "conf")]); return o
f1 = enc(i1)
for _ in range(3): o = dec(f1, enc(i2))
mx.reset_peak_memory(); E = []; D = []; t_end = time.time() + 8
while time.time() < t_end or len(E) < 5:
    t = time.perf_counter(); f2 = enc(i2); t1 = time.perf_counter(); o = dec(f1, f2); t2 = time.perf_counter()
    E.append(t1-t); D.append(t2-t1)
p1, p2, c1, c2 = [np.array(o[i][k][0]).astype(np.float32) for k in ("pts3d", "conf") for i in (0, 1)]
z = p1[..., 2]; print(json.dumps(dict(model=name, size=f"{W}x{H}", encode_ms=round(np.median(E)*1e3), decode_ms=round(np.median(D)*1e3),
  total_ms=round((np.median(E)+np.median(D))*1e3), p90_ms=round(np.percentile(np.add(E, D), 90)*1e3), fps=round(1/(np.median(E)+np.median(D)), 2), n=len(E),
  peak_mlx_gb=round(mx.get_peak_memory()/1e9, 2), rss_gb=round(psutil.Process().memory_info().rss/1e9, 2),
  nan=bool(np.isnan(p1).any()), depth_med=round(float(np.median(z)), 2), conf_med=[round(float(np.median(c)), 1) for c in (c1, c2)])))
