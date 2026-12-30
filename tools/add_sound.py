"""Give a recorded test walk a made-up sound: footsteps in time with its movement, and quiet room tone.

    python tools/add_sound.py walk.bin walk-with-sound.bin
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

RATE, CUT = 24000, 2400
raw, rows, at = Path(sys.argv[1]).read_bytes(), [], 0
while at + 8 <= len(raw):
    t, n = struct.unpack_from("<II", raw, at); rows.append((t, raw[at + 8:at + 8 + n])); at += 8 + n
rows = [(t, b) for t, b in rows if b'"type": "sound"' not in b[:60]]


def head(b): return json.loads(b[4:4 + struct.unpack_from("<I", b)[0]])


poses = [(t, np.array(h["m"])[12:15]) for t, b in rows if len(b) < 4000 for h in [head(b)] if h["type"] == "pose"]
T = np.array([t for t, _ in poses]) / 1000; P = np.array([p for _, p in poses]); rng = np.random.default_rng(1)
gone = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1))]; steps = np.interp(np.arange(.35, gone[-1], .68), gone, T)
x = np.zeros(int((rows[-1][0] / 1000 + 1) * RATE))
for i, s in enumerate(steps):
    n = int(.16 * RATE); k = np.arange(n) / RATE; soft = np.convolve(rng.normal(size=n + 31), np.hanning(32) / 16, "valid")[:n]
    hit = (.9 * np.sin(2 * np.pi * (82 + 6 * (i % 2)) * k) * np.exp(-k * 45) + .5 * soft * np.exp(-k * 70)) * rng.uniform(.75, 1); a = int(s * RATE); x[a:a + n] += hit[:len(x) - a]
ir = rng.normal(size=int(.7 * RATE)) * np.exp(-np.arange(int(.7 * RATE)) / RATE * 8); ir = np.convolve(ir, np.ones(6) / 6, "same"); N = 1 << int(np.ceil(np.log2(len(x) + len(ir))))
wet = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:len(x)]; tone = np.convolve(rng.normal(size=len(x)), np.hanning(200) / 100, "same")
y = x + wet / np.abs(wet).max() * .3 + tone / np.abs(tone).max() * .025; y *= .6 / np.abs(y).max()

s = y * 32767; m = np.minimum(np.abs(s), 32635).astype(int) + 132; e = np.floor(np.log2(m)).astype(int) - 7
u = (~((s < 0) * 128 | e << 4 | (m >> (e + 3)) & 15) & 255).astype(np.uint8)
j = json.dumps(dict(type="sound")).encode(); j += b" " * (-len(j) % 4)
rows += [((i + CUT) * 1000 // RATE, struct.pack("<I", len(j)) + j + u[i:i + CUT].tobytes()) for i in range(0, len(u) - CUT, CUT)]
rows.sort(key=lambda r: r[0])
Path(sys.argv[2]).write_bytes(b"".join(struct.pack("<II", t, len(b)) + b for t, b in rows)); print(len(steps), "steps,", round(rows[-1][0] / 1000), "s")
