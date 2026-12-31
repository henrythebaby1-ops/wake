"""What is this object called? A small picture model (CLIP, MIT) picks from a fixed list, on this Mac. Unsure means no name."""
import threading
from pathlib import Path

import cv2
import numpy as np

SKIP = {"person", "door", "window", "stairs", "column", "mirror", "picture"}         # nobody walks around these


class Namer:
    def __init__(self): self.net = None; self.busy = False; self.off = False

    def start(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        self.net = ort.InferenceSession(hf_hub_download("Xenova/clip-vit-base-patch32", "onnx/vision_model_quantized.onnx"), o, providers=["CPUExecutionProvider"])
        d = np.load(Path(__file__).parent / "names.npz"); self.v, self.names = d["v"], d["names"].tolist()

    def name(self, bgr):
        """(name or "", how sure)"""
        x = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
        x = ((x - np.array([.4815, .4578, .4082])) / np.array([.2686, .2613, .2758])).transpose(2, 0, 1)[None].astype(np.float32)
        e = self.net.run(None, {self.net.get_inputs()[0].name: x})[0][0]; z = self.v @ (e / np.linalg.norm(e)) * 100; z = np.exp(z - z.max()); z /= z.sum(); i = int(z.argmax())
        return self.names[i], float(z[i])

    def ask(self, bgr, tell):
        """Name a picture in the background, then call tell(name, sure)."""
        if self.busy or self.off: return
        self.busy = True
        def work():
            try:
                if self.net is None: self.start()
                tell(*self.name(bgr))
            except Exception: self.off = True                                          # no internet for the first download: it stays "this object"
            finally: self.busy = False
        threading.Thread(target=work, daemon=True).start()
