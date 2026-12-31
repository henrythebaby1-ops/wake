"""Insomnia: models from words, from a picture, or from a CAD file that needs fixing. Everything runs on this Mac."""
import asyncio
import gc
import json
import re
import secrets
import struct
import threading
import time
from pathlib import Path

import numpy as np
from aiohttp import web

from . import solid
from .designs import DESIGNS, closest, words as plain
from .guess import Guess
from .solid import Trouble

HOME = Path.home() / ".cache/wake/insomnia"
FILES = dict(paint=("https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx", "lama.onnx", 208_044_816),
             lift=("https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt", "model.ckpt", 1_677_246_742),
             cut=("https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx", "isnet.onnx", 178_648_008))
WRITER = "mlx-community/Qwen3.5-4B-MLX-4bit"               # Apache 2.0
WRITER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "model.safetensors.index.json", "model.safetensors")

# taught with the closest of the designs in designs.py
GUIDE = """You design solid 3D objects by writing a short recipe. Write only the recipe, in one ```python block. No explanation.

Millimetres. x is right, y is back, z is up. Every shape is made centred on 0,0,0; use move to place it.
Shapes: box(x, y, z, r=0) with rounded upright edges r; cylinder(r, h); cone(r, h, r2=0); sphere(r); tube(r, h, wall); ring(r, thick) a doughnut lying flat; prism(sides, r, h); extrude([[x,y],...], h) an outline pulled up; lathe([[r,z],...]) an outline spun around z, r never below 0; hull(a, b, ...) shrink-wrap; around(shape, n) n copies spread evenly around the middle, so move the shape outwards first.
Change a shape: .move(x, y, z) .turn(x, y, z) in degrees .scale(x, y, z) .mirror(1,0,0) .color("name")
Colours: white grey black red orange yellow green blue purple pink brown wood silver gold teal
Combine: a + b joins, a - b cuts b away, a & b keeps the overlap.
Also: numbers, + - * /, sin(degrees) cos(degrees) sqrt min max round, and for loops over range(n). Nothing else: no import, no def, no if, no lists of shapes.

Rules: start from the example that is closest to the request, keep the parts that fit, and change, add or remove the rest. Shapes and counts named in the request matter most. first name the main sizes as plain numbers so they can be changed. Work out each position from those names. Stand the object on z = 0. Parts must touch or overlap by 1 mm. Cutting shapes must stick out 1 mm past the surface. Give realistic sizes and colours. End with result = ..."""


TWEAK = """You adjust ready-made 3D designs. You get a design's name, its numbers and a request. If changing numbers or painting it one colour is enough, answer with only the lines that change, like
shelves = 6
height = 900
paint = blue
size = 0.5
where size makes the whole thing smaller or bigger (tiny is 0.4, small 0.6, big 1.5, giant 3). Work out words like half, double or taller from the current numbers. Do not repeat numbers that stay the same. If the request needs a different thing, or parts that this design does not have, or parts taken away, answer with the single word REWRITE."""
TWEAKED = [("a table with four legs\nlength = 1200\ndepth = 700\nheight = 740\ntop = 30\nleg = 60\n\nRequest: a low black table", "height = 400\npaint = black"), ("a mug\nradius = 40\nheight = 95\nwall = 4\nhandle = 24\n\nRequest: a mug without a handle", "REWRITE"), ("a mug\nradius = 40\nheight = 95\nwall = 4\nhandle = 24\n\nRequest: a mug twice as tall", "height = 190"), ("a rocket\nradius = 22\nbody = 110\nnose = 50\nfin = 34\n\nRequest: a tiny green rocket", "size = 0.4\npaint = green"), ("a table with four legs\nlength = 1200\ndepth = 700\nheight = 740\ntop = 30\nleg = 60\n\nRequest: a round table with one leg", "REWRITE")]


class Job:
    def __init__(self): self.id, self.text, self.part, self.out, self.error, self.stop, self.at = secrets.token_hex(8), "Starting", 0., None, None, False, time.time()
    def say(self, text=None, part=None):
        if self.stop: raise Trouble("Stopped.")
        if text: self.text = text
        if part is not None: self.part = part


def fetch(url, path, size, job, name):
    """Resumable download, with progress."""
    import urllib.request
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): return path
    tmp = path.with_suffix(path.suffix + ".part")
    for go in range(6):
        have = tmp.stat().st_size if tmp.exists() else 0
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "wake"}), timeout=60) as r, open(tmp, "ab" if r.status == 206 else "wb") as f:
                if r.status != 206: have = 0
                size = have + int(r.headers.get("Content-Length") or size)
                while b := r.read(1 << 20): f.write(b); have += len(b); job.say(f"Downloading the {name}, first time only: {have / 1e9:.1f} of {size / 1e9:.1f} GB", have / size)
            if have == size: tmp.rename(path); return path
        except OSError:
            if go == 5: raise Trouble("The download stopped. Check the internet, then try again: it carries on where it left off.") from None
        time.sleep(1 + go)
    raise Trouble("The download was cut short. Try again: it carries on where it left off.")


class Insomnia:
    def __init__(self, local):
        self.local, self.jobs, self.made, self.lock, self.writer, self.seen = local, {}, {}, threading.Lock(), None, 0.
        self.guess = Guess(HOME / "lama.onnx"); self.polisher = None; self.shining = threading.Lock()

    # ---- Polish ----
    def get_polisher(self, job):
        import mlx.core as mx
        from .polish import FILES as F, REPO, convert
        out = HOME.parent / "difix.safetensors"
        if out.exists(): return "ready"
        d = HOME.parent / "difix"
        for k, size in F.items(): (d / k).parent.mkdir(parents=True, exist_ok=True); fetch(f"https://huggingface.co/{REPO}/resolve/main/{k}", d / k, size, job, "Difix")
        job.text = "Getting it ready"; convert(d, out); mx.clear_cache()
        for k in F: (d / k).unlink()                                                # only the converted copy is needed
        return "ready"

    def shine(self, body):
        import cv2
        from .polish import Polisher
        im = cv2.imdecode(np.frombuffer(body, np.uint8), 1)
        if im is None or im.shape[0] % 64 or im.shape[1] % 64 or max(im.shape) > 1280: raise ValueError
        with self.shining:
            if self.polisher is None: self.polisher = Polisher(HOME.parent / "difix.safetensors")
            return cv2.imencode(".jpg", self.polisher(im[..., ::-1])[..., ::-1], [1, 94])[1].tobytes()

    async def polish_ready(self, req): self.local(req); return web.json_response(dict(ready=(HOME.parent / "difix.safetensors").exists()))

    async def polish(self, req):
        self.local(req)
        if not (HOME.parent / "difix.safetensors").exists(): raise web.HTTPConflict(text="Difix isn’t here yet.")
        if self.lock.locked(): raise web.HTTPConflict(text="Insomnia is busy making a model. Try again when it’s done.")
        try: return web.Response(body=await asyncio.to_thread(self.shine, await req.read()), content_type="image/jpeg")
        except ValueError: raise web.HTTPBadRequest() from None

    # ---- the three ways in ----
    def words(self, job, ask, recipe=""):
        ask = ask.strip()[:1000]
        if not ask: raise Trouble("Say what you want to make.")
        near, sure = closest(ask)
        if not recipe:
            for d in near:                                      # just what the library holds: no need to ask a model
                if set(re.findall(r"\d+", ask)) <= set(re.findall(r"\d+", d[0])) and plain(ask) - {"a", "an", "the", "please", "make", "me", "simple"} <= plain(d[0]) and closest(ask)[1]: job.say("Opening the design", .9); return self.recipe(d[2].strip())
        self.load(job)
        if recipe or sure:
            done = self.tweak(job, ask, recipe or near[0][2].strip(), "the current design" if recipe else near[0][0])
            if done: return done
        show = near or [d for d in DESIGNS if d[0] in ("a robot", "a curved vase", "a rocket")]; show = show[:1] if recipe else show[::-1]
        chat = [dict(role="system", content=GUIDE + "".join(f"\n\nRequest: {n}\n```python\n{t.strip()}\n```" for n, _, t in show))]
        chat.append(dict(role="user", content=f"Request: {ask}" if not recipe else f"Here is a recipe:\n```python\n{recipe[:8000]}\n```\nChange it: {ask}\nWrite the whole new recipe."))
        for go in range(4):
            job.say("Working out the shape" if not go else "Fixing a step that didn’t work", .1); text = self.write(job, chat, .0 if not go else .35)
            found = re.search(r"```(?:python)?\s*\n(.*?)(?:```|$)", text, re.S); text = (found.group(1) if found else text).strip()
            try:
                out, _ = solid.build(text); loose = len([p for p in out.one().decompose() if p.volume() > out.one().volume() * 1e-4])
                if loose > 1 and go < 2: raise Trouble(f"the result is in {loose} separate pieces. Move the parts so that they touch or overlap")
                return self.recipe(text)
            except Trouble as e: chat = chat[:2] + [dict(role="assistant", content=f"```python\n{text}\n```"), dict(role="user", content=f"That recipe failed: {e}. Write the whole recipe again with that fixed.")]
        raise Trouble("That one didn’t work out. Say it more simply, or describe the parts one by one.")

    def tweak(self, job, ask, text, name):
        """Try to answer a request by changing only the numbers of a design that already works."""
        job.say("Looking at the closest design", .1); knobs = solid.build(text)[1]; plain_ = "\n".join(f"{k} = {v}" for k, v in knobs); chat = [dict(role="system", content=TWEAK)]
        for q, a in TWEAKED: chat += [dict(role="user", content="Design: " + q), dict(role="assistant", content=a)]
        said = self.write(job, chat + [dict(role="user", content=f"Design: {name}\n{plain_}\n\nRequest: {ask}")], 0., 90)
        if "REWRITE" in said.upper(): return None
        now, paint, new, big = dict(knobs), None, {}, 1.
        for k, v in re.findall(r"^\s*(\w+)\s*=\s*[\"']?([\w.-]+)", said, re.M):
            if k == "paint" and v.lower() in solid.COLOURS: paint = v.lower()
            elif k == "size" and k not in now:
                try: big = min(max(float(v), .05), 20)
                except ValueError: return None
            elif k in now:
                try: x = float(v)
                except ValueError: return None
                new[k] = int(x) if x == int(x) else x
            else: return None
        new = {k: v for k, v in new.items() if v != now[k]}
        if not new and not paint and big == 1: return None
        for k, v in new.items(): text = re.sub(rf"^{k} = .*$", f"{k} = {v}", text, count=1, flags=re.M)
        if paint: text = re.sub(r"\nresult = result\.color\(\"\w+\"\)\s*$", "", text) + f'\nresult = result.color("{paint}")'
        if big != 1: text = "size = " + f"{big:g}\n" + re.sub(r"\nresult = result\.scale\(size\)\s*$", "", text) + "\nresult = result.scale(size)"
        try: return self.recipe(text)
        except Trouble: return None

    def recipe(self, text, change=None):
        out, knobs = solid.build(text, change); return self.keep(out.parts, recipe=text, knobs=knobs, kind="words")

    def picture(self, job, data):
        import cv2
        from . import lift
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None: raise Trouble("That picture can’t be opened. Use a JPEG or PNG.")
        if img.dtype != np.uint8: img = (img / 257).astype(np.uint8)
        k = 1600 / max(img.shape[:2]); img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        import onnxruntime as ort
        cut = fetch(*self.file("cut"), job, "background remover"); w = HOME / "triposr.safetensors"
        if not w.exists(): raw = fetch(*self.file("lift"), job, "picture model"); job.say("Preparing the picture model", 1); tmp = w.with_suffix(".tmp"); lift.convert(raw, tmp); tmp.rename(w); raw.unlink()
        job.say("Finding the object", .1)
        try: pic, _ = lift.cutout(img, ort.InferenceSession(str(cut), providers=["CPUExecutionProvider"]))
        except ValueError as e: raise Trouble(str(e)) from None
        import mlx.core as mx
        self.rest(); job.say("Building it in 3D", .2); net = lift.TripoSR(); net.load_weights(str(w))
        try: V, F, C = lift.shape(net, pic, say=lambda p: job.say(None, p))
        except ValueError as e: raise Trouble(str(e)) from None
        finally: del net; gc.collect(); mx.clear_cache()
        job.say("Closing the surface", .92); V = (V - [*(V.min(0) + V.max(0))[:2] / 2, V[:, 2].min()]) * 100 / np.ptp(V, 0).max(); s, note, _ = solid.better(V, F)
        ok = cv2.imencode(".jpg", (pic[..., ::-1] * 255).astype(np.uint8), [1, 85])[1].tobytes()
        return self.keep([(s, None)] if s is not None else [], soft=(V, F, C), kind="picture", photo=ok, note=dict(solid=note["solid"], said=[]))

    def file(self, k): url, name, size = FILES[k]; return url, HOME / name, size

    def cad(self, job, data, name):
        job.say("Reading the file", .1); v, f = solid.read(data, name)
        if len(f) > 1_500_000: raise Trouble("That file has over 1.5 million triangles, which is too many here.")
        job.say("Repairing it", .3); s, note, raw = solid.better(v, f); before = v[f].astype(np.float32)
        return self.keep([(s, None)] if s is not None else [], soft=None if s is not None else (*raw, None), kind="cad", note=note, before=before, name=re.sub(r"[^\w .-]", "", Path(name).stem)[:60])

    # ---- the text model ----
    def load(self, job):
        self.seen = time.time()
        if self.writer: return
        d = HOME / "writer"
        for n in WRITER_FILES: fetch(f"https://huggingface.co/{WRITER}/resolve/main/{n}", d / n, 3_034_300_695 if n == "model.safetensors" else 1, job, "text model")
        job.say("Waking the text model", .05); from mlx_lm import load; self.writer = load(str(d), tokenizer_config=dict(trust_remote_code=False))

    def write(self, job, chat, heat, most=1100):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        net, words = self.writer; out, n = "", 0
        for r in stream_generate(net, words, words.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False), max_tokens=most, sampler=make_sampler(temp=heat)):
            out += r.text; n += 1; job.say(None, min(.95, .1 + n / 600))
            if out.count("```") >= 2 or "REWRITE" in out: break
            if r.text.endswith("\n"):                              # stuck saying the same thing
                last = [l for l in out.splitlines() if l.strip()]
                if len(last) > 6 and last.count(last[-1]) > 3 and len(last[-1]) > 12: out = "\n".join(last[:last.index(last[-1]) + 1]); break
        self.seen = time.time(); return out

    def rest(self):
        """Give the memory back."""
        if self.writer:
            import mlx.core as mx
            self.writer = None; gc.collect(); mx.clear_cache()

    # ---- results ----
    def keep(self, parts, soft=None, **more):
        i = secrets.token_hex(8); self.made[i] = dict(parts=parts, soft=soft, **more)
        while len(self.made) > 12: self.made.pop(next(iter(self.made)))
        return i

    def pack(self, i):
        """What the page draws: corners, normals and colours of every triangle."""
        m = self.made[i]
        if m["soft"] is not None:
            V, F, C = m["soft"]; t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            P, N, C = t, N[F], (np.full(t.shape, 190, np.uint8) if C is None else (C[F] * 255).astype(np.uint8))
        else:
            got = solid.pack(m["parts"]); P = np.concatenate([t for t, _ in got]); C = np.concatenate([np.broadcast_to(np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)], np.uint8), t.shape) for t, c in got]); N = creased(P)
        P = P.reshape(-1, 3).astype("<f4"); lo, hi = P.min(0), P.max(0); size = (hi - lo).tolist(); vol = sum(p.volume() for p, _ in m["parts"]); b = m.get("before"); b = b"" if b is None else b.reshape(-1, 3).astype("<f4").tobytes()
        h = dict(id=i, kind=m["kind"], n=len(P), size=size, volume=vol, solid=bool(m["parts"]), recipe=m.get("recipe"), knobs=m.get("knobs"), note=m.get("note"), before=len(b) // 12, photo=len(m.get("photo", b"")))
        h = json.dumps(h).encode(); h += b" " * (-len(h) % 4); return struct.pack("<I", len(h)) + h + P.tobytes() + b + (np.clip(N, -1, 1).reshape(-1, 3) * 127).astype(np.int8).tobytes() + C.reshape(-1, 3).tobytes() + m.get("photo", b"")

    def save(self, i, kind, k=1.):
        m = self.made[i]
        if kind == "stl":
            if not m["parts"]: raise Trouble("This one isn’t a closed solid, so it can’t be saved for printing. Save it as OBJ instead.")
            s = solid.Solid(m["parts"]).one(); return solid.stl(s.scale([k, k, k]) if k != 1 else s)
        out, at = ["# Wake Insomnia, mm"], 1
        if m["soft"] is not None: V, F, C = m["soft"]; groups = [(V, F, C)]
        else: groups = [(np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts), [int(solid.COLOURS.get(c, "#b9c0c8")[j:j + 2], 16) / 255 for j in (1, 3, 5)]) for s, c in m["parts"] for q in [s.to_mesh()]]
        for j, (V, F, C) in enumerate(groups):
            C = np.broadcast_to(np.array([.75, .75, .75] if C is None else C), V.shape); out.append(f"o part{j + 1}"); out += [f"v {a:.4f} {b:.4f} {c:.4f} {d:.3f} {e:.3f} {f:.3f}" for (a, b, c), (d, e, f) in zip((V * k).tolist(), C.tolist())]; out += [f"f {a} {b} {c}" for a, b, c in (F + at).tolist()]; at += len(V)
        return "\n".join(out).encode()

    # ---- web ----
    def routes(self): return [web.get("/insomnia", self.page), web.post("/insomnia/{what:words|picture|cad|brush|polisher}", self.begin), web.get("/polish", self.polish_ready), web.post("/polish", self.polish), web.post("/guess", self.imagine), web.get("/insomnia/designs", self.designs), web.get("/insomnia/job/{id}", self.watch), web.delete("/insomnia/job/{id}", self.halt), web.post("/insomnia/build", self.rebuild), web.get("/insomnia/model/{id}", self.model), web.get("/insomnia/save/{id}.{kind:stl|obj}", self.download)]

    async def page(self, req): self.local(req); return web.FileResponse(Path(__file__).parent / "web/insomnia.html", headers={"Cache-Control": "no-store"})

    async def designs(self, req): self.local(req); return web.json_response([n[0].upper() + n[1:] for n, _, _ in DESIGNS])

    async def begin(self, req):
        self.local(req); what, job = req.match_info["what"], Job()
        if any(j.out is None and j.error is None for j in self.jobs.values()): raise web.HTTPConflict(text="Something is already being made.")
        if what == "words": q = await req.json(); run = lambda: self.words(job, str(q.get("ask", "")), str(q.get("recipe") or ""))
        elif what == "brush": run = lambda: fetch(FILES["paint"][0], HOME / FILES["paint"][1], FILES["paint"][2], job, "painting model") and "ready"
        elif what == "polisher": run = lambda: self.get_polisher(job)
        else: body, name = await req.read(), req.query.get("name", ""); run = (lambda: self.picture(job, body)) if what == "picture" else (lambda: self.cad(job, body, name))
        self.jobs = {k: j for k, j in self.jobs.items() if time.time() - j.at < 3600}; self.jobs[job.id] = job

        def go():
            try:
                with self.lock: job.out = run()
            except Trouble as e: job.error = str(e)
            except Exception as e: print("Insomnia:", type(e).__name__, e, flush=True); job.error = "Something went wrong while making it. Try again, or try something simpler."
        threading.Thread(target=go, daemon=True).start(); return web.json_response(dict(job=job.id))

    async def imagine(self, req):
        self.local(req)
        if not self.guess.path.exists(): raise web.HTTPConflict(text="The painting model isn’t here yet.")
        try: return web.Response(body=await asyncio.to_thread(self.guess, await req.read(), [float(req.query[k]) for k in ("x", "y", "z")], float(req.query["h"])), content_type="application/octet-stream")
        except (ValueError, KeyError): raise web.HTTPBadRequest() from None

    def job(self, req):
        self.local(req); j = self.jobs.get(req.match_info["id"])
        if not j: raise web.HTTPNotFound()
        return j

    async def watch(self, req): j = self.job(req); return web.json_response(dict(text=j.text, part=j.part, out=j.out, error=j.error))
    async def halt(self, req): self.job(req).stop = True; return web.Response(status=204)

    async def rebuild(self, req):
        self.local(req); q = await req.json()
        try: i = await asyncio.to_thread(self.recipe, str(q.get("recipe", "")), {str(k): v for k, v in dict(q.get("change") or {}).items() if type(v) in (int, float)}); return web.Response(body=await asyncio.to_thread(self.pack, i), content_type="application/octet-stream")
        except Trouble as e: return web.json_response(dict(error=str(e)), status=422)

    async def model(self, req):
        self.local(req); i = req.match_info["id"]
        if i not in self.made: raise web.HTTPNotFound()
        return web.Response(body=await asyncio.to_thread(self.pack, i), content_type="application/octet-stream")

    async def download(self, req):
        self.local(req); i, kind = req.match_info["id"], req.match_info["kind"]
        if i not in self.made: raise web.HTTPNotFound()
        try: k = min(max(float(req.query.get("scale", 1)), 1e-3), 1e3)
        except ValueError: raise web.HTTPBadRequest() from None
        try: b = await asyncio.to_thread(self.save, i, kind, k)
        except Trouble as e: raise web.HTTPConflict(text=str(e)) from None
        return web.Response(body=b, content_type="model/" + kind, headers={"Content-Disposition": f'attachment; filename="{self.made[i].get("name") or "insomnia"}.{kind}"'})


def creased(P, sharp=35):
    """Normals that are smooth across gentle bends and crisp at edges."""
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(n, axis=1, keepdims=True); u = n / np.maximum(area, 1e-12); flat = P.reshape(-1, 3); _, at = np.unique(np.round(flat / max(np.ptp(flat, 0).max(), 1e-9) * 1e6).astype(np.int64), axis=0, return_inverse=True); at = at.ravel()
    order = np.argsort(at, kind="stable"); start = np.flatnonzero(np.r_[True, np.diff(at[order]) > 0]); count = np.diff(np.r_[start, len(at)]); N = np.repeat(u, 3, 0).copy(); f = order // 3; most = min(int(count.max()), 48)
    for k in range(1, most):                                      # each corner adds the faces around it that lean less than `sharp` away
        for s in (1,):
            pos = np.arange(len(order)); base = np.repeat(start, count); c = np.repeat(count, count); on = c > k; other = f[base + (pos - base + k) % c]; me = f; ok = on & ((u[me] * u[other]).sum(1) > np.cos(np.radians(sharp))); np.add.at(N, order[ok], u[other[ok]])
    return (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).reshape(-1, 3, 3)
