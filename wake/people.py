"""Find people in a picture, so they can be left out of the world.

people.onnx is torchvision's LRASPP MobileNetV3 (BSD 3-Clause), made smaller to the one question "is this a person?".
"""
from pathlib import Path

import cv2
import numpy as np

net = None


def chance(rgb):
    """Per pixel, how likely it belongs to a person."""
    global net
    if net is None:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 2; net = ort.InferenceSession(str(Path(__file__).with_name("people.onnx")), o, providers=["CPUExecutionProvider"])
    return net.run(None, {"picture": np.ascontiguousarray(rgb, np.float32)})[0]


def mask(rgb):
    """People and a margin around them, as true and false in the size of the picture. None when nobody is there."""
    h, w = rgb.shape[:2]; k = 400 / max(h, w); small = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    m = (np.asarray(chance(small), np.float32) > .22).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, 4] < 60: m[lab == i] = 0                      # specks
    if not m.any(): return None
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
