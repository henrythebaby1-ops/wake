"""Turn the list of things Wake can name into numbers once, so the app never needs the text model.

    python tools/make_names.py        (needs: pip install 'tokenizers<1')
"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download as get
from tokenizers import Tokenizer

THINGS = """chair|office chair|armchair|sofa|bench|stool|table|desk|bed|cupboard|bookshelf|shelf|drawers|fridge|oven|sink|toilet|bathtub|washing machine|television|computer|monitor|laptop|keyboard|printer|lamp|plant|flowers|vase|box|bag|backpack|suitcase|bin|bottle|cup|bowl|book|clock|mirror|picture|statue|bust|helmet|toy|teddy bear|globe|ball|guitar|piano|drum|bicycle|motorbike|car|scooter|pram|shoe|coat|pillow|fan|radiator|heater|fireplace|door|window|stairs|column|counter|tool box|ladder|tent|umbrella|tree|bush|rock|fountain|dog|cat|person"""
NOT = "an empty room|a wall|a floor|a ceiling|a blurry picture|a corridor|clutter|many different things|grass|the sky"
R = "Xenova/clip-vit-base-patch32"; tok = Tokenizer.from_file(get(R, "tokenizer.json")); net = ort.InferenceSession(get(R, "onnx/text_model_quantized.onnx")); out = []
names = THINGS.split("|") + [""] * len(NOT.split("|"))
for t in ["a photo of a " + t for t in THINGS.split("|")] + ["a photo of " + t for t in NOT.split("|")]:
    e = net.run(None, {"input_ids": np.array([tok.encode(t).ids], np.int64)})[0][0]; out.append(e / np.linalg.norm(e))
np.savez_compressed("wake/names.npz", v=np.array(out, np.float32), names=np.array(names)); print(len(out), "names")
