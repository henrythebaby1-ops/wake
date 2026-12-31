"""Messages from the engine to a viewer: JSON, or a small binary header plus typed arrays."""
import json
import struct

import cv2
import numpy as np


def pack(header, *payload):
    h = json.dumps(header).encode(); h += b" " * (-len(h) % 4)      # keep typed arrays aligned
    return b"".join([struct.pack("<I", len(h)), h, *payload])


def chunk_message(kf, hidden=None):
    """16 bytes per point (position and radius as normalised uint16, colour as uint8, normal as int8), then the photo."""
    p, r = kf.shown, kf.rad; n = len(p)
    lo = p.min(0) if n else np.zeros(3); size = np.maximum(p.max(0) - lo, 1e-6) if n else np.ones(3)
    rm = float(r.max()) if n else 1.
    q = np.empty((n, 4), np.uint16); q[:, :3] = np.round((p - lo) / size * 65535)
    q[:, 3] = np.maximum(1, np.round(r / rm * 65535))
    if hidden is not None: q[hidden, 3] = 0
    c = np.full((n, 4), 255, np.uint8); c[:, :3] = kf.colors
    d = np.zeros((n, 4), np.int8); d[:, :3] = kf.normals
    f, (w, h), photo = kf.f, kf.wh, kf.jpg.tobytes()               # the photo is projected back onto the points
    return pack(dict(type="chunk", id=kf.id, n=n, grid=list(kf.pts.shape[1::-1]), lens=[f / w, f / h], photo=len(photo), gain=[round(float(g), 3) for g in kf.gain], m=kf.M.T.ravel().tolist(), lo=lo.tolist(), size=size.tolist(), rad=rm,
                     r50=float(np.median(r)) if n else 0), q.tobytes(), c.tobytes(), d.tobytes(), photo)


def finish_messages(p):
    """The finished surface: which points it replaces, then one patch of triangles per photo."""
    for i, bits in p["veil"]: yield pack(dict(type="veil", id=i, n=len(bits)), bits.tobytes())
    for i, v, d, f in p["skin"]:
        lo = v.min(0); size = np.maximum(v.max(0) - lo, 1e-6); n = len(v); q = np.zeros((n, 4), np.uint16); q[:, :3] = np.round((v - lo) / size * 65535); c = np.ascontiguousarray(d); wide = n > 65535
        yield pack(dict(type="skin", id=i, nv=n, nt=len(f), wide=wide, lo=lo.tolist(), size=size.tolist()), q.tobytes(), c.tobytes(), f.astype(np.uint32 if wide else np.uint16).tobytes())
    if p.get("fill") is not None:                                   # smooth guesses where no picture reached
        v, c, f, look = p["fill"]; lo = v.min(0); size = np.maximum(v.max(0) - lo, 1e-6); n = len(v); q = np.zeros((n, 4), np.uint16); q[:, :3] = np.round((v - lo) / size * 65535)
        im, uv, on = look or (None, None, np.zeros(n, bool)); jpg = b"" if im is None else cv2.imencode(".jpg", im[..., ::-1], [1, 90])[1].tobytes()        # the texture carried on from around them
        yield pack(dict(type="fill", closed=bool(p.get("closed")), nv=n, nt=len(f), lo=lo.tolist(), size=size.tolist(), jpg=len(jpg)), q.tobytes(), np.c_[c, on * 255].astype(np.uint8).tobytes(), f.astype(np.uint32).tobytes(), b"" if im is None else np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16).tobytes(), jpg)
    yield json.dumps(dict(type="finished"))


def messages(kind, p):
    """The messages (str or bytes) that describe one engine event."""
    if kind == "pose": return [json.dumps(dict(type="pose", m=np.round(p["m"].T.ravel(), 5).tolist(), f=p["f"], w=p["w"], h=p["h"]))]
    if kind == "chunk": return [chunk_message(p["kf"]), json.dumps(dict(type="path", add=np.round(p["kf"].M[:3, 3], 4).tolist()))]
    if kind == "hide": return [pack(dict(type="hide", id=p["id"], n=len(p["idx"])), p["idx"].tobytes())]
    if kind == "object": return [pack(dict(type="object", n=len(p["points"]), air=len(p["air"]), p=p["p"], r=p["r"], metre=p["metre"]), p["points"].tobytes(), p["air"].tobytes())]
    if kind == "finished": return finish_messages(p)
    if kind == "poses": return [json.dumps(dict(type="poses", poses=[[i, M.T.ravel().tolist()] for i, M in p["poses"]], path=p["path"], loop=p["loop"]))]
    return [json.dumps(dict(type=kind, **p))]
