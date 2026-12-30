"""Feed a rendered walk through the live engine at real-time speed and compare with ground truth.

python tools/evaluate.py walk_dir model fps [frames] [out.npz]
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent.parent))
from wake.engine import Engine  # noqa: E402


def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


d, key, fps = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
gt = np.load(d / "poses.npy"); poses, log = {}, []


def emit(kind, p):
    if kind == "pose": poses[p["t"]] = p["m"]
    if kind in ("poses", "error"): log.append((kind, p.get("loop") or p, round(time.time() - t0, 1)))


SENSORS = "--no-sensors" not in sys.argv
wob = np.random.default_rng(1).normal(0, .5, (4000, 3)); wob = np.stack([np.convolve(w, np.ones(9) / 3, "same") for w in wob.T], 1)


def sensor(i):
    """Phone orientation as a real one reports it: 2 deg/min heading drift, half a degree of wobble."""
    if not SENSORS: return {}
    err = Rotation.from_euler("yxz", [2 * i / fps / 60 + wob[i, 0], wob[i, 1], wob[i, 2]], degrees=True)
    R = (err * Rotation.from_matrix(gt[i][:3, :3])).as_matrix()
    return dict(q=Rotation.from_matrix(R).as_quat().tolist(), up=(R.T @ [0, -1, 0]).tolist())


t0 = time.time(); e = Engine(emit, key); e.portrait = False
while e.model is None: time.sleep(.1)
data = [f.read_bytes() for f in sorted(d.glob("*.jpg"))[:end]]; t0 = time.time(); lost = 0
for i, j in enumerate(data):
    while time.time() < t0 + i / fps: time.sleep(.002)
    e.submit(j, dict(t=i, **sensor(i))); lost += e.state == "lost"
time.sleep(1.2); st = e.stats()
ids = sorted(k for k in poses if k is not None); P = np.array([poses[i][:3, 3] for i in ids]); G = gt[:, :3, 3]
s, R, t = umeyama(P, G[ids]); err = np.linalg.norm(s * P @ R.T + t - G[ids], axis=1)
length = np.linalg.norm(np.diff(G[:len(data)], axis=0), axis=1).sum()
print(f"{key} @{fps:g}fps walk {length:.1f} m | poses {len(ids)}/{len(data)} lost {lost} | ATE rmse {np.sqrt((err**2).mean()):.3f} m max {err.max():.2f}"
      f" | scale {s:.2f} phi {e.phi:.3f} (true .781) misses {e.misses}")
kf = np.array([k.M[:3, 3] for k in e.kfs]); at = [k.t for k in e.kfs]; s, R, t = umeyama(kf, G[at]); err = np.linalg.norm(s * kf @ R.T + t - G[at], axis=1)
W = np.concatenate([k.world()[k.votes < 2] for k in e.kfs])[::23]; W = s * W @ R.T + t
# distance of every sampled point to the nearest true surface (axis-aligned boxes of the test scene)
import importlib.util  # noqa: E402
sp = importlib.util.spec_from_file_location("walk", Path(__file__).with_name("make_walk.py")); mw = importlib.util.module_from_spec(sp); sp.loader.exec_module(mw)
best = np.full(len(W), 1e9)
for b in mw.B:
    q = np.maximum(b[:3] - W, W - b[3:6]); out = np.linalg.norm(np.maximum(q, 0), axis=1); best = np.minimum(best, np.where(out > 0, out, -q.max(1)))
print(f"FINAL path rmse {np.sqrt((err**2).mean()):.3f} m max {err.max():.2f} | surface error median {np.median(best)*100:.1f} cm p90 {np.percentile(best, 90)*100:.1f} cm")
print(st); print("events", log)
if len(sys.argv) > 5 and sys.argv[5].endswith('npz'):
    snap, path = e.snapshot()
    W = np.concatenate([k.world()[k.votes < 2] for k, _ in snap]); C = np.concatenate([k.colors[k.votes < 2] for k, _ in snap])
    np.savez(sys.argv[5], w=(s * W @ R.T + t).astype(np.float32), c=C, path=s * np.array(path) @ R.T + t, gt=G[:len(data)])
e.stop()
