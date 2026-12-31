"""Guess missing: paint what the camera never saw. LaMa imagines the picture, and the surface around each hole carries on into it."""
import threading

import cv2
import numpy as np

N, REACH = 512, 120                                             # picture size, and how far from something seen a guess may go


def carry(depth, hole):
    """Fill depth into the hole. Flat surfaces are linear in 1/depth, so a membrane over 1/depth carries walls and floors on."""
    seen = (depth > 0) & ~hole; inv = np.where(seen, 1 / np.maximum(depth, 1e-6), 0).astype(np.float32); big = inv.max() or 1.
    # a hole beside a near object is the background it hides: let go of the near side
    k = np.ones((41, 41), np.uint8); back = cv2.erode(np.where(seen, inv, big * 9).astype(np.float32), k); hold = seen & (inv < back * 1.3)
    levels, v, w = [], np.where(hold, inv, 0).astype(np.float32), hold.astype(np.float32)
    while min(v.shape) > 4: levels.append((v, w)); a = cv2.resize(w, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); v = cv2.resize(v * w, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-6) * (a > 0); w = (a > 0).astype(np.float32)
    out = np.full(v.shape, (v * w).sum() / max(w.sum(), 1), np.float32); out = np.where(w > 0, v, out).astype(np.float32); cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4
    for v, w in levels[::-1]:
        out = cv2.resize(out, v.shape[::-1], interpolation=cv2.INTER_LINEAR)
        for _ in range(60): out = np.where(w > 0, v, cv2.filter2D(out, -1, cross, borderType=cv2.BORDER_REPLICATE)).astype(np.float32)
    return 1 / np.maximum(out, big / 400)


def ground(up, h):
    """How far away the floor is along every ray, for a camera h above it. 0 where the ray never meets it."""
    t = np.tan(np.radians(37.5)); u = ((np.arange(N) + .5) / N * 2 - 1) * t; fall = -(u[None] * up[0] - u[:, None] * up[1] - up[2])
    return np.where(fall > .02, h / np.maximum(fall, .02), 0).astype(np.float32), fall


def fill(paint, raw, up=None, h=0.):
    """raw: N x N x (r, g, b, depth), top row first, depth 0 where nothing is known. Returns the picture and the depth of the guess."""
    rgb, depth = np.clip(raw[..., :3], 0, 1).astype(np.float32), raw[..., 3].astype(np.float32); hole = (depth <= 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))); keep = st[:, 4] > 60; keep[0] = False; big = keep[lab]
    share = float(big.mean())
    if share < .004 or share > .8: return None
    ring = np.ones((7, 7), np.uint8); mask = cv2.dilate((big | (hole > 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
    img = paint(rgb * (1 - mask[..., None]), mask.astype(np.float32))
    away, which = cv2.distanceTransformWithLabels(big.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); near = away <= REACH
    z = carry(depth, big)
    if up is not None and h > 0:
        zf, fall = ground(up, h); seen = ~big & (depth > 0); low = seen & (zf > 0) & (np.abs(depth / np.maximum(zf, 1e-6) - 1) < .15)
        on = np.zeros(which.max() + 1, bool); on[which[low]] = True                 # does the nearest thing seen lie on the floor?
        z = np.where((zf > 0) & (on[which] | (z > zf) | ((fall > .7) & (away > 25))), zf, z)       # nothing sits below the floor, and it goes on under your feet
    edge = (cv2.dilate(big.astype(np.uint8), ring) > 0) & ~big & (depth > 0)
    out = np.where(big & near, z, np.where(edge, depth, 0)).astype("<f4"); return img, out


class Guess:
    def __init__(self, path): self.path, self.net, self.lock, self.idle = path, None, threading.Lock(), None

    def paint(self, rgb, mask):
        if self.net is None:
            import onnxruntime as ort
            o = ort.SessionOptions(); o.intra_op_num_threads = 4; o.log_severity_level = 3; self.net = ort.InferenceSession(str(self.path), o, providers=["CPUExecutionProvider"])
        a, b = self.net.get_inputs(); y = self.net.run(None, {a.name: rgb.transpose(2, 0, 1)[None], b.name: mask[None, None]})[0][0].transpose(1, 2, 0)
        return np.clip(y, 0, 255).astype(np.uint8)

    def rest(self):
        with self.lock: self.net = None

    def __call__(self, body, up=None, h=0.):
        if len(body) != N * N * 16: raise ValueError("wrong size")
        raw = np.nan_to_num(np.frombuffer(body, "<f4").reshape(N, N, 4), posinf=0, neginf=0)
        with self.lock: got = fill(self.paint, raw, up, h)
        if self.idle: self.idle.cancel()
        self.idle = threading.Timer(60, self.rest); self.idle.daemon = True; self.idle.start()
        if not got: return b""
        img, z = got; j = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(); return z.tobytes() + j
