<img src="wake/web/logo.svg" alt="" width="72">

# Wake

![A corridor rebuilt in 3D, with the path walked in blue](docs/wake.jpg)

Your phone streams what its camera sees. Your Mac turns it into a 3D world while you walk, and keeps everything you have passed, so you can turn around and look at it from any angle.

Everything runs on the Mac. No video leaves your network.

[Explore a recorded walk in your browser](https://henrythebaby1-ops.github.io/wake/) (25 MB, a computer-rendered test building).

## Start

You need a Mac with Apple silicon (built and measured on an M1 with 16 GB), and a phone on the same Wi-Fi.

```bash
./start.command
```

The first start installs the Python packages and downloads the model. Then:

1. Scan the code on the Mac with your phone and open the link.
2. The phone warns that the connection isn't private. The Mac signs its own certificate, because phones only allow camera access on encrypted pages. Choose **Show Details**, then **visit this website** (Android: **Advanced**, then **Proceed**).
3. Tap **Start**, allow the camera and motion access, and walk.

If the phone can't reach the Mac, check that macOS allows incoming connections for Python (System Settings, Network, Firewall), and that the Wi-Fi isn't a guest network that keeps devices apart.

To try it without a phone: `./start.command --video some-walk.mov`

## Look around

| | |
|---|---|
| **Follow** | Behind the phone, looking in through walls and ceilings |
| **Phone view** | Through the camera |
| **Above** | The whole map |
| **Free** | Wherever you like |

Drag to look, scroll to zoom, right-drag to slide, `W A S D` to move, `Q` `E` for down and up, `B` to look behind. **Details** has the model choice, point size, and saving the world as a PLY file.

## Install it as an app

In Chrome or Edge, press **Install** in the viewer. In Safari, choose **File, Add to Dock**. Wake then opens in its own window. Start `./start.command` first, because the Mac still does the work. The web demo installs the same way, and also plays offline once it has been watched to the end.

Everything can be done from the keyboard: `Tab` to move between controls, arrow keys to look around, `+` and `-` to zoom, `1` to `4` for the viewpoints, `Esc` to close Details. Wake follows your system's reduced motion, contrast and transparency settings.

## Which model

Measured on an M1 with 16 GB. "Update" is one new view: encode plus decode, on its own.

| Model | Input | Update | Peak model memory | Camera step error |
|---|---|---|---|---|
| **DuneMASt3R small** (default) | 336×252 | 0.26 s | 1.6 GB | 1.2°, 6.5 cm |
| DuneMASt3R base | 448×336 | 0.53 s | 2.3 GB | 0.6°, 7.6 cm |
| MASt3R ViT-Large | 512×384 | 0.84 s | 2.8 GB | 0.15°, 1.7 cm |
| StreamVGGT, ported to the Mac | 336×252 | 0.75 s, rising to 1.8 s after 39 frames | 2.5 GB, rising to 4.1 GB | lost its position at the first corner |

StreamVGGT's memory is the reason it is not in the app: it grows with every frame. Base and full see fewer views per second, so they lose track more easily. Walk more slowly with them.

With the small model on a rendered 46 m loop, where the true path is known:

- tracking was never lost, and the finished path was off by 21 cm on average (RMS)
- the median surface point was 20 cm from the true wall or floor, and one in ten was over 60 cm off
- before the loop closes, drift reaches a few metres; recognising the starting point pulls it straight
- the first part of the room appeared about 0.4 s after the video started
- the view ran at 60 fps while mapping. New geometry arrives about 1 to 3 times a second.

These numbers come from rendered video with even light and textured walls. Blank walls, mirrors, glass, darkness and fast turns are harder. Sizes are estimates, not measurements.

Run them yourself:

```bash
.venv/bin/python tools/make_walk.py walk
.venv/bin/python bench/bench_mlx.py small 336 252 walk/00000.jpg walk/00005.jpg
.venv/bin/python tools/evaluate.py walk small 15
.venv/bin/python tools/measure_view.py
```

## How it works

- `wake/engine.py` follows the camera on every frame with corner tracking, and asks the network for depth a few times a second. Each view keeps only surface that no earlier view covered. Recognised places correct the drift.
- `wake/model.py` runs DuneMASt3R and MASt3R through [mlx-mast3r](https://github.com/Aedelon/mlx-mast3r). The base decoder is paired with the encoder it was trained with, because the published pairing gives noise.
- `wake/server.py` serves the viewer to this Mac only, and the camera page to the phone behind a random key.
- `wake/web/` is the viewer and the camera page. Points are drawn as small discs lying on their surface.

## Licences

The model weights download from their authors and are not in this repository. They are **CC BY-NC-SA 4.0: non-commercial use only**. [MASt3R](https://github.com/naver/mast3r) and [DUNE](https://github.com/naver/dune) are by Naver Labs Europe, mlx-mast3r is Apache-2.0, and three.js is MIT.
