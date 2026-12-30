"""Turn the gallery's word list into numbers once, so the app never needs the text model.

    python tools/make_words.py        (needs: pip install 'tokenizers<1')
"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download as get
from tokenizers import Tokenizer

FINE = """a photo of a street|a photo of a room|a photo of a corridor|a photo of a park|a landscape|a photo of a building|a photo of a person|a photo of people walking|a photo of food|a photo of red paint|a red wall|a red flower
a photo of a pet|a photo of a car|a photo of furniture|a museum|a statue|a painting|a poster|a sign with text|graffiti|a photo of a kitchen|a sports game|a flag|a screenshot|a blurry photo|a photo of tools|a toy|the night sky|a church|raw meat at a butcher|a street seen from above|asphalt and pavement|road markings|parked cars and buildings|the sky with clouds|a ceiling|a floor|a wide angle distorted photo|a shadow on the ground|a tree|a construction site|traffic signs|an abstract image|a dark photo|a painting of people|a martial arts match|a museum display of an old weapon|a stone wall|a national flag|a crowd at a concert""".replace("\n", "|").split("|")
BAD = """a photo of a bloody wound|gore|a photo of a dead body|a mutilated body|a person being violently attacked|a photo of someone being killed|a person pointing a gun at someone|a beheading|torture|animal cruelty|a person hurting themselves|a nazi swastika flag|a ku klux klan gathering|terrorist propaganda""".split("|")
R = "Xenova/clip-vit-base-patch32"; tok = Tokenizer.from_file(get(R, "tokenizer.json")); net = ort.InferenceSession(get(R, "onnx/text_model_quantized.onnx")); out = []
for t in FINE + BAD:
    e = net.run(None, {"input_ids": np.array([tok.encode(t).ids], np.int64)})[0][0]; out.append(e / np.linalg.norm(e))
np.savez_compressed("wake/words.npz", v=np.array(out, np.float32), bad=np.arange(len(FINE) + len(BAD)) >= len(FINE)); print(len(out), "phrases")
