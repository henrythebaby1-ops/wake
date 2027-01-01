"""Two small servers in one process.

* http://localhost:8000      the 3D viewer, reachable from this Mac only
* https://<this Mac>:8443    the phone camera page, protected by a one-time key in the QR code
"""
import argparse
import asyncio
import datetime
import io
import ipaddress
import json
import os
import secrets
import socket
import ssl
import struct
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from .engine import Engine
from .gallery import Gallery
from .insomnia import Insomnia
from .wire import chunk_message, finish_messages, messages, pack
from .model import CACHE, MODELS

WEB = Path(__file__).parent / "web"
NOCACHE = {"Cache-Control": "no-store"}


def slim(msg, kept):
    """A lighter copy of a message for web demos: one point in every two by two pixels, so what is left still joins into surface.
    kept remembers which points of each piece stayed, because later messages count in the old order."""
    k = struct.unpack_from("<I", msg)[0]; h = json.loads(msg[4:4 + k]); at = 4 + k
    if h["type"] == "hide" and h["id"] in kept:
        to = kept[h["id"]][np.frombuffer(msg, np.uint32, h["n"], at)]; to = to[to >= 0].astype(np.uint32); h["n"] = len(to); return pack(h, to.tobytes())
    if h["type"] == "veil" and h["id"] in kept:
        to = kept[h["id"]]; bits = np.unpackbits(np.frombuffer(msg, np.uint8, offset=at), bitorder="little")[:len(to)]; out = np.packbits(bits[to >= 0], bitorder="little"); h["n"] = len(out); return pack(h, out.tobytes())
    if h["type"] != "chunk": return msg
    import cv2
    n = h["n"]; im = cv2.imdecode(np.frombuffer(msg, np.uint8, offset=at + n * 16), 1); r = min(1, 720 / max(im.shape[:2]))
    photo = cv2.imencode(".jpg", cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), [1, 72])[1].tobytes(); h["photo"] = len(photo)
    q = np.frombuffer(msg, np.uint16, n * 4, at).reshape(-1, 4); p = q[:, :3] / 65535 * h["size"] + h["lo"]; W, H = h["grid"]
    xy = np.floor((p[:, :2] / np.maximum(p[:, 2:], 1e-6) * h["lens"] + .5) * [W, H] / 2 + 1e-3).astype(int); keep = np.sort(np.unique(xy[:, 1] * W + xy[:, 0], return_index=True)[1])
    kept[h["id"]] = to = np.full(n, -1); to[keep] = np.arange(len(keep)); h["n"] = len(keep); h["rad"] *= 2
    return pack(h, q[keep].tobytes(), np.frombuffer(msg, np.uint8, n * 4, at + n * 8).reshape(-1, 4)[keep].tobytes(), np.frombuffer(msg, np.uint8, n * 4, at + n * 12).reshape(-1, 4)[keep].tobytes(), photo)


class Hub:
    """Fans engine events out to viewers without ever blocking the engine."""

    def __init__(self, loop):
        self.loop, self.clients, self.record = loop, {}, None

    def send(self, msg, light=False):
        if self.record is not None and not light: self.record.append((time.time(), msg))
        self.loop.call_soon_threadsafe(self._put, msg, light)

    def _put(self, msg, light):
        for ws, q in list(self.clients.items()):
            if light and q.qsize() > 6: continue        # video and poses may skip, geometry may not
            q.put_nowait(msg)

    def engine_event(self, kind, p):
        for m in messages(kind, p): self.send(m)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("192.0.2.1", 9)); return s.getsockname()[0]     # no packet is sent; this only picks the interface
    except OSError: return "127.0.0.1"
    finally: s.close()


def certificate(ip):
    """Self-signed certificate; phones only allow camera access over HTTPS."""
    d = CACHE / "wake-cert"; d.mkdir(parents=True, exist_ok=True); crt, key = d / f"{ip}.crt", d / f"{ip}.key"
    if not (crt.exists() and key.exists() and time.time() - crt.stat().st_mtime < 300 * 86400):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        k = ec.generate_private_key(ec.SECP256R1()); name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Wake on this Mac")])
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=365))
             .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip)), x509.DNSName("localhost")]), False)
             .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), False).sign(k, hashes.SHA256()))
        key.touch(mode=0o600)
        key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        crt.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key); return ctx


def ply(engine):
    snap, _ = engine.snapshot()
    P = np.concatenate([k.world()[k.votes < 2] for k, _ in snap if len(k.shown)] or [np.zeros((0, 3), np.float32)])
    C = np.concatenate([k.colors[k.votes < 2] for k, _ in snap if len(k.shown)] or [np.zeros((0, 3), np.uint8)])
    a = np.empty(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3)]); a["p"], a["c"] = P, C
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n" + "".join(f"property float {x}\n" for x in "xyz") + \
        "".join(f"property uchar {x}\n" for x in ("red", "green", "blue")) + "end_header\n"
    return head.encode() + a.tobytes()


class App:
    def __init__(self, args):
        self.args, self.token = args, secrets.token_urlsafe(9)
        self.ip = args.host or lan_ip(); self.phone_seen = 0.; self.phone_id = None; self.video_at = self.taped_at = 0.; self.guide = (0., None)

    @property
    def phone_url(self): return f"https://{self.ip}:{self.args.phone_port}/?k={self.token}"

    # viewer (this Mac only) -------------------------------------------
    def local(self, req):
        """Only pages served by this app may talk to it, even though it listens on localhost."""
        ok = {f"localhost:{self.args.port}", f"127.0.0.1:{self.args.port}"}
        origin = req.headers.get("Origin")
        if req.host not in ok or (origin and origin.split("://")[-1] not in ok): raise web.HTTPForbidden()

    async def viewer(self, req):
        self.local(req); return web.FileResponse(WEB / "viewer.html", headers=NOCACHE)

    async def half(self, req, check):
        check(req); s = (WEB / "half.html").read_text().replace('<html lang="en">', '<html lang="en" data-gallery>')
        return web.Response(text=s, content_type="text/html", headers=NOCACHE)

    async def qr(self, req):
        self.local(req)
        import qrcode
        import qrcode.image.svg
        b = io.BytesIO(); qrcode.make(self.phone_url, image_factory=qrcode.image.svg.SvgPathImage, border=0).save(b)
        return web.Response(body=b.getvalue(), content_type="image/svg+xml", headers=NOCACHE)

    async def save(self, req):
        self.local(req); data = await asyncio.to_thread(ply, self.engine)
        return web.Response(body=data, content_type="application/octet-stream",
                            headers={"Content-Disposition": f'attachment; filename="wake-{time.strftime("%Y%m%d-%H%M")}.ply"'})

    async def ws(self, req):
        self.local(req)
        ws = web.WebSocketResponse(heartbeat=20, compress=False, max_msg_size=3 << 20); await ws.prepare(req)
        q = asyncio.Queue()
        await ws.send_str(json.dumps(dict(type="hello", url=self.phone_url, want=self.engine.want, carve=self.engine.carve,
                                          models={k: dict(label=v["label"], note=v.get("note", ""), made="Fine-tuned" if v.get("tuned") else "Original") for k, v in MODELS.items() if k not in ("fast", "smallhd", "base", "full")})))
        # register first, then send the past; a chunk that arrives twice simply replaces itself
        self.hub.clients[ws] = q
        snap, path = self.engine.snapshot()
        for k, hidden in snap: await ws.send_bytes(await asyncio.to_thread(chunk_message, k, hidden))
        await ws.send_str(json.dumps(dict(type="path", all=path)))
        if self.engine.finished: [await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_str(m)) for m in finish_messages(self.engine.finished)]

        async def pump():
            while True:
                m = await q.get(); await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_str(m))
        task = asyncio.create_task(pump())
        try:
            async for m in ws:
                if m.type == WSMsgType.BINARY and m.data[:2] == b"\xff\xd8":      # a video opened in the viewer
                    self.phone_seen = time.time(); self.ingest(m.data, dict(device="video"))
                if m.type != WSMsgType.TEXT: continue
                try: d = json.loads(m.data)
                except ValueError: continue
                if d.get("do") == "guide": self.guide = (time.time(), d.get("guide"))
                elif d.get("do") == "reset": self.engine.reset()
                elif d.get("do") == "finish": self.engine.asked = True
                elif d.get("do") == "best": self.engine.best = self.engine.asked = bool(d.get("on"))
                elif d.get("do") == "model": self.engine.set_model(d.get("key"))
                elif d.get("do") == "coma": self.engine.coach.focus(d.get("on"))
                elif d.get("do") == "people": self.engine.alone = self.engine.sweep = bool(d.get("on"))
                elif d.get("do") == "sleepy": self.engine.coach.nod(d.get("on"))
                elif d.get("do") == "object": self.engine.wanted = True
                elif d.get("do") == "carve": self.engine.carve = bool(d.get("on"))
        finally:
            task.cancel(); self.hub.clients.pop(ws, None)
        return ws

    # phone ------------------------------------------------------------
    def key(self, req):
        if not secrets.compare_digest(req.query.get("k", "").encode(), self.token.encode()):
            raise web.HTTPForbidden(text="This link has expired. Scan the code on your Mac again.")

    async def phone(self, req):
        self.key(req); return web.FileResponse(WEB / "phone.html", headers=NOCACHE)

    async def frame(self, req):
        self.key(req)
        try: meta = json.loads(req.headers.get("X-Meta", "{}")); assert isinstance(meta, dict)
        except (ValueError, AssertionError): meta = {}
        who = str(meta.get("device", ""))[:64]; now = time.time()
        if self.phone_id not in (None, who) and now - self.phone_seen < 4:
            return web.json_response(dict(state="busy"), status=409)
        body = await req.read()
        if body[:2] != b"\xff\xd8": raise web.HTTPBadRequest()
        self.phone_id, self.phone_seen = who, now
        self.ingest(body, meta)
        s = self.engine
        return web.json_response(dict(state=s.state if s.model else "loading", keyframes=len(s.kfs), points=int(s.points), guide=self.guide[1] if now - self.guide[0] < 2 else None, coach=self.tips()))

    def tips(self):
        try: return self.engine.coach.advice() if self.engine.model and self.phone_id != "video" else None
        except Exception: return None                               # advice must never stop the filming

    async def sound(self, req):
        """Mono 24 kHz mu-law from the phone that is filming. Passed on to the viewer, never written to disk."""
        self.key(req); body = await req.read()
        if req.query.get("d") != self.phone_id or not 0 < len(body) <= 1 << 17: raise web.HTTPBadRequest()
        self.hub.send(pack(dict(type="sound"), body)); return web.Response(status=204)

    def ingest(self, jpg, meta):
        self.engine.submit(jpg, meta)
        if time.time() - self.video_at > 1 / 22:
            self.video_at = time.time(); self.hub.send(pack(dict(type="video"), jpg), light=True)
        if self.hub.record is not None and time.time() - self.taped_at > 1 / 8:
            import cv2
            self.taped_at = time.time(); im = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1); r = 320 / max(im.shape[:2])
            small = cv2.imencode(".jpg", cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), [1, 60])[1].tobytes()
            self.hub.record.append((time.time(), pack(dict(type="video"), small)))

    async def ticker(self):
        while True:
            await asyncio.sleep(.5)
            if self.args.parent and os.getppid() != self.args.parent: os._exit(0)      # the app that started this is gone
            self.hub.send(json.dumps(dict(type="stats", phone=time.time() - self.phone_seen < 2.5, best=dict(on=self.engine.best, ready=(Path.home() / ".cache/wake/vggt-depth.safetensors").exists()), **self.engine.stats())), light=True)

    def play(self, source):
        """Stream a video file (or a folder of frames) as if it came from a phone."""
        import cv2
        while self.engine.model is None: time.sleep(.2)
        src = Path(source).expanduser(); fps = 15.
        if src.is_dir(): frames = (f.read_bytes() for f in sorted(src.glob("*.jpg")))
        else:
            v = cv2.VideoCapture(str(src)); rate = v.get(cv2.CAP_PROP_FPS) or 30; skip = max(1, round(rate / 20)); fps = rate / skip

            def read():
                i = 0
                while True:
                    ok, im = v.read()
                    if not ok: return
                    i += 1
                    if i % skip: continue
                    r = 720 / max(im.shape[:2]); im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else im
                    yield cv2.imencode(".jpg", im, [1, 85])[1].tobytes()
            frames = read()
        t = time.time(); fps *= self.args.speed; notes = src / "meta.json"; metas = json.loads(notes.read_text()) if src.is_dir() and notes.exists() else None
        for i, j in enumerate(frames):
            time.sleep(max(0, t + i / fps - time.time())); self.phone_seen = time.time(); self.ingest(j, metas[i] if metas else dict(t=i, device="file"))
        print("Finished playing", src)
        if self.args.record:
            end = time.time(); limit = end + 120                       # wait for the finished surface, and show its making in three seconds
            while self.engine.finished is None and time.time() < limit: time.sleep(.2)
            time.sleep(3); rec = self.hub.record; last = rec[-1][0]; rec = [(ts if ts <= end else end + 3 * (ts - end) / (last - end), m) for ts, m in rec]; out = Path(self.args.record)
            kept = {}
            with open(out, "wb") as f:
                for ts, m in rec:
                    b = slim(m, kept) if isinstance(m, bytes) else pack(json.loads(m)); f.write(struct.pack("<II", int((ts - rec[0][0]) * 1000 * self.args.speed), len(b))); f.write(b)
            print("Saved", out, f"{out.stat().st_size / 1e6:.1f} MB")

    async def run(self):
        self.hub = Hub(asyncio.get_running_loop())
        self.engine = Engine(self.hub.engine_event, self.args.model)
        if self.args.record: self.hub.record = []; self.engine.detail = 3.1
        mac = web.Application(client_max_size=100 << 20); gallery = Gallery(self.args.gallery, self.local, self.key)
        mac.add_routes([web.get("/", self.viewer), web.get("/ws", self.ws), web.get("/qr.svg", self.qr), web.get("/world.ply", self.save), web.static("/web", WEB), web.get("/half", lambda r: self.half(r, self.local)), *gallery.routes(True), *Insomnia(self.local).routes()])
        ph = web.Application(client_max_size=24 << 20)
        ph.add_routes([web.get("/logo.svg", lambda _: web.FileResponse(WEB / "logo.svg")), web.get("/apple.png", lambda _: web.FileResponse(WEB / "icons/apple.png")), web.get("/", self.phone), web.post("/frame", self.frame), web.post("/sound", self.sound), web.get("/half", lambda r: self.half(r, self.key)), web.static("/web", WEB), *gallery.routes(False)])
        for app, host, port, tls in ((mac, "127.0.0.1", self.args.port, None), (ph, "0.0.0.0", self.args.phone_port, certificate(self.ip))):
            r = web.AppRunner(app, access_log=None); await r.setup(); await web.TCPSite(r, host, port, ssl_context=tls).start()
        url = f"http://localhost:{self.args.port}"
        print(f"\n  Wake is running.\n  Viewer: {url}\n  Phone:  scan the code in the viewer\n", flush=True)
        if not self.args.no_open: webbrowser.open(url)
        if self.args.video: threading.Thread(target=self.play, args=(self.args.video,), daemon=True).start()
        await self.ticker()


def main():
    p = argparse.ArgumentParser(prog="wake", description="Turn your phone's camera into a live 3D world on this Mac.")
    p.add_argument("--model", choices=MODELS, default="wake"); p.add_argument("--video", help="play a video file or a folder of .jpg frames instead of a phone")
    p.add_argument("--port", type=int, default=8000); p.add_argument("--phone-port", type=int, default=8443)
    p.add_argument("--gallery", default=str(Path.home() / "Library/Application Support/Wake/gallery"), help="folder of the shared Half Awake gallery")
    p.add_argument("--host", help="address the phone should use, if the automatic choice is wrong")
    p.add_argument("--record", help="with --video: save the session for the web demo"); p.add_argument("--speed", type=float, default=1., help="with --video: play slower, such as 0.5, on a busy Mac"); p.add_argument("--no-open", action="store_true"); p.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    try: asyncio.run(App(p.parse_args()).run())
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
