"""The shared gallery of Half Awake. Everything stays on this Mac.

A picture is checked in memory by two small models before anything is written. A blocked picture is dropped and never reaches the disk.
If the check cannot run, nothing is accepted.
"""
import asyncio
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

NUDE = ("AdamCodd/vit-base-nsfw-detector", "onnx/model_quantized.onnx")            # Apache 2.0
CLIP = ("Xenova/clip-vit-base-patch32", "onnx/vision_model_quantized.onnx")        # MIT
WHY = dict(nude="This picture looks like it has nudity or sexual content, so it was blocked and deleted.",
           harsh="This picture looks like it has violence, gore or hate symbols, so it was blocked and deleted.")


def look(im, side, mean, std):
    x = cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    return ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)


def parts(im, flat):
    """What a person would see: the whole picture, and for panoramas ordinary views all around, so nothing hides in a corner."""
    h, w = im.shape[:2]; out = []
    if not flat:
        s = 384; f = s / 2; y, x = np.mgrid[0:s, 0:s] + .5; v = np.stack([(x - s / 2) / f, -(y - s / 2) / f, -np.ones_like(x)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True)
        for pitch, n in ((0, 8), (-50, 5), (50, 4)):
            c, t = np.cos(np.radians(pitch)), np.sin(np.radians(pitch)); a = np.stack([v[..., 0], v[..., 1] * c - v[..., 2] * t, v[..., 1] * t + v[..., 2] * c], -1)
            for k in range(n):
                u = (np.arctan2(a[..., 0], -a[..., 2]) / (2 * np.pi) + .5 + k / n) % 1; q = .5 - np.arcsin(np.clip(a[..., 1], -1, 1)) / np.pi
                out.append(cv2.remap(im, (u * (w - 1)).astype(np.float32), (q * (h - 1)).astype(np.float32), cv2.INTER_LINEAR))
        return out
    out.append(im); s = min(h, w); L = max(h, w)
    for i in range(max(2, round(L / s * 1.5))):                                       # squares along the long side, then quarters
        o = round((L - s) * i / max(1, round(L / s * 1.5) - 1)) if L > s else 0; out.append(im[:, o:o + s] if w >= h else im[o:o + s])
    return out + [im[a:a + h // 2, b:b + w // 2] for a in (0, h - h // 2) for b in (0, w - w // 2)]


class Judge:
    def __init__(self): self.lock = threading.Lock(); self.nets = None

    def start(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        o = ort.SessionOptions(); o.intra_op_num_threads = 4
        self.nets = [ort.InferenceSession(hf_hub_download(*m), o, providers=["CPUExecutionProvider"]) for m in (NUDE, CLIP)]
        d = np.load(Path(__file__).parent / "words.npz"); self.words, self.bad = d["v"], d["bad"]

    def scores(self, im, flat):
        """Highest chance of (nudity, violence or hate) over all parts."""
        with self.lock:
            if self.nets is None: self.start()
            nude = harsh = 0.
            for p in parts(im, flat):
                if p.std() < 4: continue                                                # an empty wall or a black border
                z = self.nets[0].run(None, {self.nets[0].get_inputs()[0].name: look(p, 384, .5, .5)})[0][0]; nude = max(nude, float(1 / (1 + np.exp(z[0] - z[1]))))
                e = self.nets[1].run(None, {self.nets[1].get_inputs()[0].name: look(p, 224, np.array([.4815, .4578, .4082]), np.array([.2686, .2613, .2758]))})[0][0]
                z = self.words @ (e / np.linalg.norm(e)) * 100; z = np.exp(z - z.max()); harsh = max(harsh, float(z[self.bad].sum() / z.sum()))
            return nude, harsh

    def verdict(self, im, flat):
        n, h = self.scores(im, flat); return "nude" if n > .4 else "harsh" if h > .7 else None


class Gallery:
    MOST = 500

    def __init__(self, folder, owner, guest):
        """owner / guest: raise unless the request comes from this Mac / from a phone with the key"""
        self.dir = Path(folder); self.dir.mkdir(parents=True, exist_ok=True); self.owner, self.guest, self.judge = owner, guest, Judge(); self.busy = asyncio.Lock()
        self.db = sqlite3.connect(self.dir / "gallery.db"); self.db.row_factory = sqlite3.Row
        self.db.executescript("create table if not exists view(id text primary key, title text, flat real, at real, hidden int default 0); create table if not exists mark(id text, who text, kind text, primary key(id, who, kind));")

    def routes(self, mine):
        ok = self.owner if mine else self.guest

        def safe(f):
            async def g(req): ok(req); return await f(req, mine)
            return g
        return [web.get("/gallery", safe(self.list)), web.post("/gallery", safe(self.add)), web.get(r"/gallery/{id:[\w-]+}{size:(\.small)?}.jpg", safe(self.picture)),
                web.post(r"/gallery/{id:[\w-]+}/{kind:like|report}", safe(self.mark)), *([web.delete(r"/gallery/{id:[\w-]+}", safe(self.remove))] if mine else [])]

    async def list(self, req, mine):
        r = self.db.execute("select view.*, (select count(*) from mark m where m.id=view.id and kind='like') likes, exists(select 1 from mark m where m.id=view.id and kind='like' and who=?) mine from view "
                            + ("" if mine else "where hidden=0 ") + "order by hidden, likes desc, at desc limit 100", (req.query.get("me", ""),)).fetchall()
        return web.json_response([dict(id=x["id"], title=("Reported: " if x["hidden"] else "") + x["title"], flat=x["flat"], likes=x["likes"], mine=bool(x["mine"]), owner=mine) for x in r], headers={"Cache-Control": "no-store"})

    async def add(self, req, mine):
        no = lambda why, code=422: web.json_response(dict(why=why), status=code)
        if self.db.execute("select count(*) from view").fetchone()[0] >= self.MOST: return no("The gallery is full. Delete some views first.")
        body = await req.read()
        try: flat = float(req.query.get("flat", 0))
        except ValueError: flat = 0.
        flat = flat if 20 <= flat <= 120 else 0.
        im = await asyncio.to_thread(self.open, body)
        if im is None: return no("That isn’t a picture Wake can open.")
        if not flat and abs(im.shape[1] / im.shape[0] - 2) > .05: flat = 66.              # not a panorama, whatever the sender says
        async with self.busy:
            try: bad = await asyncio.to_thread(self.judge.verdict, im, flat)
            except Exception as e: print("Picture check failed:", e, flush=True); return no("The picture check isn’t working right now, so nothing was shared.", 503)
        if bad: return no(WHY[bad])
        i = secrets.token_urlsafe(9); h, w = im.shape[:2]                                 # saved afresh, so location and other hidden details are gone
        for name, most in (("", 4096), (".small", 480)):
            k = min(1, most / max(h, w)); cv2.imwrite(str(self.dir / f"{i}{name}.jpg"), cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        title = " ".join("".join(c for c in req.query.get("title", "") if c.isprintable()).split())[:60] or "View"
        with self.db: self.db.execute("insert into view(id,title,flat,at) values(?,?,?,?)", (i, title, flat, time.time()))
        return web.json_response(dict(id=i), status=201)

    @staticmethod
    def open(body):
        n = np.frombuffer(body, np.uint8)
        if len(n) < 100 or not (body[:2] == b"\xff\xd8" or body[:8] == b"\x89PNG\r\n\x1a\n" or body[8:12] == b"WEBP"): return None
        try: im = cv2.imdecode(n, cv2.IMREAD_COLOR)
        except cv2.error: return None
        if im is None or min(im.shape[:2]) < 64: return None
        k = min(1, 4096 / max(im.shape[:2])); return cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im

    def row(self, req, mine):
        r = self.db.execute("select * from view where id=?" + ("" if mine else " and hidden=0"), (req.match_info["id"],)).fetchone()
        if r is None: raise web.HTTPNotFound()
        return r

    async def picture(self, req, mine): return web.FileResponse(self.dir / f"{self.row(req, mine)['id']}{req.match_info['size']}.jpg", headers={"Cache-Control": "no-store"})

    async def mark(self, req, mine):
        i, kind, who = self.row(req, mine)["id"], req.match_info["kind"], req.query.get("me", "")[:64]
        with self.db:
            if kind == "report": self.db.execute("update view set hidden=1 where id=?", (i,))
            elif not self.db.execute("delete from mark where id=? and who=? and kind=?", (i, who, kind)).rowcount: self.db.execute("insert into mark values(?,?,?)", (i, who, kind))
        return web.json_response({})

    async def remove(self, req, mine):
        i = self.row(req, mine)["id"]
        with self.db: self.db.execute("delete from view where id=?", (i,)); self.db.execute("delete from mark where id=?", (i,))
        for n in ("", ".small"): (self.dir / f"{i}{n}.jpg").unlink(missing_ok=True)
        return web.json_response({})
