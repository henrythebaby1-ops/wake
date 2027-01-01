"""The same mapping engine as on the Mac, running inside a browser worker (Pyodide).

The neural network runs on the GPU in nn.js. While Python waits for it, the worker keeps
handling video frames, so tracking continues.
"""
import json
import sys
import time
import types
from collections import deque
from pathlib import Path

import js
import numpy as np
from pyodide.ffi import run_sync, to_js

# what the engine expects from the Mac and does not need here
mx = types.ModuleType("mlx.core"); mx.get_active_memory = mx.get_cache_memory = lambda: 0; mx.clear_cache = lambda: None
ml = types.ModuleType("mlx"); ml.core = mx
ps = types.ModuleType("psutil"); ps.Process = lambda: types.SimpleNamespace(memory_info=lambda: types.SimpleNamespace(rss=0)); ps.virtual_memory = lambda: types.SimpleNamespace(available=0)
sys.modules.update({"mlx": ml, "mlx.core": mx, "psutil": ps})

model = types.ModuleType("wake.model"); model.CACHE = Path("/tmp"); model.MODELS = {k: dict(label=v) for k, v in dict(fast="Fast", small="Small", base="Base", basehd="Base HD", smallhd="Small HD").items()}


class Model:
    def __init__(self, key, portrait=False): self.key = key; run_sync(js.wakeLoad(key)); self.orient(portrait)

    def orient(self, portrait):
        self.portrait = portrait; long, short = js.wakeGrid.to_py()
        self.grid = (long, short) if portrait else (short, long); self.h, self.w = self.grid[0] * 14, self.grid[1] * 14

    def encode(self, rgb): return run_sync(js.wakeNet.encode(to_js(rgb.reshape(-1)), *self.grid))

    def decode(self, fa, fb):
        a, b = [np.asarray(x.to_py(), np.float32).reshape(self.h, self.w, 4) for x in run_sync(js.wakeNet.decode(fa, fb, *self.grid))]
        return a[..., :3], a[..., 3], b[..., :3], b[..., 3]


model.Model = Model
sys.modules["wake.model"] = model

from wake import people  # noqa: E402
from wake.engine import Engine  # noqa: E402
from wake.wire import messages  # noqa: E402


def chance(rgb): h, w = rgb.shape[:2]; return np.asarray(run_sync(js.wakePeople(to_js(np.ascontiguousarray(rgb, np.float32).reshape(-1)), h, w)).to_py(), np.float32).reshape(h, w)


people.chance = chance


def emit(kind, p):
    for m in messages(kind, p): js.wakeEmit(to_js(m) if isinstance(m, bytes) else m)


engine = Engine(emit, "small", threads=False)


def load(): engine._ensure_model()


line = deque()          # Coma and Sleepy: pictures waiting for their turn


def behind(): return line[-1][2] - line[0][2] if line else 0.              # seconds of video still to look at


def frame(jpg, meta):
    """Look at a picture at once, or, while scanning an object or a room, put it in line so that no side is skipped."""
    now = time.time(); engine.arrive.append(now); meta = json.loads(meta)
    if not (engine.coach.coma or engine.coach.sleepy):
        line.clear(); engine.apart = 0.; engine._see((jpg.to_py(), meta))
    elif not (engine.wanted or engine.coach.sleepy and engine.coach.full):                 # while someone waits for the model, the pictures so far are enough
        line.append((bytes(jpg.to_py()), meta, now))
        if len(line) > 600: thin = list(line)[::2]; line.clear(); line.extend(thin)
    if meta.get("device") == "video": return ""
    try:
        say = engine.coach.advice(); late = behind()
        if (engine.coach.coma or engine.coach.sleepy) and late > 5: say.update(kind="slow", text="Hold still. Your computer is catching up"); say.pop("dir", None)
        return json.dumps(say)
    except Exception as e: print("coach", repr(e)); return ""


def follow():
    """Track the waiting pictures in order, up to the next one that has to be mapped."""
    t = time.time()
    while line and not engine._wanted() and time.time() - t < .08:
        n = len(line); engine.apart = 21. if engine.coach.sleepy else 8. if engine.wanted else 6.5
        for _ in range((n > 8) + (n > 40)):
            if engine.lost == 0: line.popleft()                 # every second or third one will do when there is a queue
        engine._see(line.popleft())


def step():
    """One mapping step, or a look for known places when mapping has nothing to do."""
    global work, urgent
    if line and not urgent:
        follow(); n = engine.misses; did = engine._map_next()
        if engine.misses > n:                                   # this one did not fit: move on a little instead of trying its twin
            for _ in range(min(2, len(line) - 1)): line.popleft()
        if did or line: return True
    if engine.wanted and len(engine.kfs) >= 2: work, urgent, engine.coach.at = None, True, 0; engine.coach.survey()      # someone is waiting for their model
    if urgent: return polish()
    if engine._map_next(): return True
    try: engine.coach.survey()
    except Exception as e: print("coach", repr(e))
    job, engine.recall = engine.recall, None
    if job is None: return polish()
    engine._close_loop(*job); return True


work, at, urgent = None, 0, False


def polish():
    """The next piece of fusing everything into one surface. A browser gets a slightly coarser one."""
    global work, at, urgent
    if work is None:
        if not engine.due(): urgent = False; return False
        at = engine.epoch; work = engine.finishing(detail=3.1, most=24000)
    try:
        f = round(next(work), 2)
        if at != engine.epoch: raise StopIteration
        emit("finishing", dict(f=f, what=engine.doing))
    except StopIteration: work, urgent = None, False; emit("finishing", dict(f=None, ok=True))
    except Exception: work, urgent = None, False; emit("finishing", dict(f=None)); raise
    return True


def stats(): return json.dumps(dict(type="stats", behind=round(behind(), 1), **{k: v for k, v in engine.stats().items() if k not in ("gpu_gb", "ram_gb", "free_gb")}))


def command(do, on=None):
    if do == "reset": line.clear(); engine.reset()
    elif do == "finish": engine.asked = True
    elif do == "coma": engine.coach.focus(on)
    elif do == "people": engine.alone = engine.sweep = bool(on)
    elif do == "sleepy": engine.coach.nod(on)
    elif do == "object": engine.wanted = True
    elif do == "carve": engine.carve = bool(on)
    elif do == "model": engine.set_model(on)


def debug():
    """Keyframe positions with their frame numbers, for tools/ to score."""
    return json.dumps([[k.t, *k.M[:3, 3].tolist()] for k in engine.kfs])
