<img src="wake/web/logo.svg" alt="" width="72">

# Wake

![A corridor rebuilt in 3D, with the path walked in blue](docs/wake.jpg)

Your phone streams what its camera sees. Your Mac turns it into a 3D world while you walk, and keeps everything you have passed, so you can turn around and look at it from any angle.

**[Open Wake](https://henrythebaby1-ops.github.io/wake/)**: press **Start** on your computer, then scan the code with your phone. It is free and there is nothing to install.

This is a beta. Some things are rough.

## Three ways to run it

| | You need | Good to know |
|---|---|---|
| **Website** | Chrome or Edge on a computer with a recent graphics chip, and any phone | The first visit downloads a 231 MB model. The computer does the 3D work in the browser. |
| **Mac app** | Apple silicon, macOS 14 or later | [Download Wake.dmg](https://github.com/henrythebaby1-ops/wake/releases/latest/download/Wake.dmg). Quicker updates and larger models than the website. |
| **From this code** | Apple silicon | `./start.command` |

The Mac app isn't notarized by Apple, so macOS blocks the first opening. Open it once, then go to **System Settings, Privacy & Security** and choose **Open Anyway**.

## Programs

- **Live**: film with the phone, see the world on the computer.
- **Coach**: while you film, the phone tells you what it needs, like a 3D scanner: "Scan the left side of the office chair", "Point left. I can't see that side yet", or "Stop. Point back" when it has lost its place. If it isn't sure what something is, it says "this object"; naming objects works with the Mac version only. A shaky hand doesn't count as moving fast. A round map in the corner shows what is scanned from above, with orange dots for gaps. Tap the map to enlarge it, or switch it all off with **Tips**.
- **Scan**: press **Tools**, **Scan an object** (or `G`) on the computer to see the grid on every surface, then click an object. Wake cuts it out of the room and makes a closed model of squares. Drag any point and its neighbours follow. Orange points are guesses for sides the camera never saw. Download it in any of the 14 file types listed under Coma.
- **Walk**: press **Walk** (or `5`) to move through your world like a game. `W A S D` or the arrow keys walk, the mouse looks, `Shift` runs, `Space` jumps, and walls stop you.
- **Sleep**: put the phone on something that moves, such as a cart, a robot vacuum or a bike mount, and tap once. The phone's screen goes dark and it maps by itself. It stops after three minutes without movement. Double-tap to wake it.
- **Half Awake**: look around real streets, zoom from close up to a "tiny planet", and move along the street. **Turn** makes your own round view: turn on the spot and the phone's pictures are joined. **Views** is the shared gallery.
- **Sleepy**: scan a whole room. Press **Tools**, **Sleepy**, stand in the middle and turn slowly: once for the walls, once for the floor, once for the ceiling. Three rings show what is still missing. Wake then lines the pictures up and closes the room by itself: floor, ceiling and straight walls, with gaps painted in the texture around them. It relies on the phone's motion sensors. In two computer-made rooms the surfaces were typically 9 and 15 cm off, so it is a likeness, not a floor plan.
- **Remove people**: press **Tools**, **Remove people**, before or after filming. A small AI on your own device finds people in every picture and leaves them out, and other views or the gap filler close the hole. On a real recording of two people walking around a desk, points on people went from 13.5% of the world to 0.2%. The camera picture and **Replay** still show them, and so do the photos inside a saved world.
- **Coma**: 3D scan one object. Press **Tools**, **Coma**, put the object in the middle of the phone's picture and walk around it. Phone and computer both show which of its 12 sides are still missing, and when to film it from above. Then press **Make the model**, adjust it and download it as GLB, USDZ, STL, 3MF, OBJ, PLY, STEP, glTF, DAE, DXF, X3D, WRL, AMF or OFF. STEP opens in CAD programs as a solid made of flat facets, not as exact curves. STL, DXF and STEP carry no colours. Sizes are estimates. On the website Coma looks at the pictures in order instead of skipping any, so after a quick walk it needs a while to catch up: about 40 seconds for a 22-second walk on an M1.
- **Insomnia** (Mac only): press **Tools**, **Make a model**. **Words** turns a description into a solid model with sliders; it starts from 32 built-in designs and a small language model changes or writes the rest, so it is best at clear shapes. **Picture** makes a model from a photo of one object, and guesses the sides the photo doesn't show. **CAD file** repairs an STL or OBJ: it closes holes, turns faces the right way and removes doubled ones (export STEP files as STL first). Save as STL or OBJ. The first use downloads the models: about 3 GB for words, 1.9 GB for pictures.
- **Screen share**: press a button on the computer, type the code on the phone, and see the computer's screen.
- **Videos**: use a video from the phone's gallery or the computer in place of the live camera.

**Sound**: the phone sends what it hears along with the picture. Press **Sound** in the viewer to listen live; it comes from where the phone is in the view. It starts switched off, because a phone in the same room would hear the speakers and echo, so use headphones there. **Mute** on the phone stops it, and a switch before **Start** keeps the microphone off altogether.

**Replay**: walk through it again from any moment, with the camera picture and the sound, while you look around freely. The world builds up again as the phone saw it. Play it at half, double or four times the speed. Mapping carries on in the meantime. The recording lives in the open page and is gone when you close or reload it, unless you press **Save world**, which puts it in the file.

**Realistic**: when the phone stops for a few seconds, Wake lines all its photos up with each other, fuses their depth into one continuous surface, and lays the sharpest photo over each part of it. The live points are replaced when it is ready (about 25 s after a 46 m walk on an M1, and about 30 s for a 20 s walk on the website). Press **Realistic** to switch between the two. The Mac version also has **Best quality** in **Settings**: a second, much larger model measures every view again first. That takes a few minutes, and its first use downloads 3.8 GB.

**Blind spots**: small places the camera never saw are closed with a smooth patch in the colours around them, and the floor carries on under furniture. The phone still asks you to scan them, and real footage replaces the patch. The outer edge of a scan stays open.

**Polish** (Mac only): hold the view still and [Difix](https://huggingface.co/nvidia/difix) by NVIDIA cleans up the picture in about 5 to 8 seconds. It changes the picture on screen, not the 3D world, and it can invent small details such as writing. The first use downloads 3.8 GB and needs about 6 GB of free memory. NVIDIA allows it for research and evaluation only.

**Guess missing** (Mac only): AI paints in walls, floors and other parts the camera never saw. It looks around from where the phone stood, picks up to eight views with the most holes and takes about 4 seconds for each on an M1. Everything it adds has purple stripes, because it is made up. Press the button again to hide it. Guesses are left out of saved worlds and exports. The first use downloads a 208 MB model.

The viewer also has a **map** you can pin places on, **GPS** with 3D arrows to a pin on both the computer and the phone, and **Save world** and **Open world**. GPS here means guidance inside the mapped place. It doesn't use satellites, and its distances are estimates.

`./stay-awake.command` keeps a Mac awake for three hours.

## Start from the code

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
| **Walk** | On foot, as in a game |

Drag to look, scroll to zoom, right-drag to slide, `W A S D` to move, `Q` `E` for down and up, `B` to look behind. **Tools** has the map, scanning and the other extras. **Settings** has the model choice, point size, and saving the world as a PLY file.

## Install the web app

In Chrome or Edge, press **Install** in the viewer. In Safari, choose **File, Add to Dock**; on an iPhone, **Share, Add to Home Screen**. The installed app fills the screen with your first click. Press `Esc` or the full screen button to leave, `F` to switch. iPhones don't let web pages go full screen, but an app on the Home Screen opens without the browser's bars.

Everything can be done from the keyboard: `Tab` to move between controls, arrow keys to look around, `+` and `-` to zoom, `1` to `4` for the viewpoints, `Esc` to close Tools. Wake follows your system's reduced motion, contrast and transparency settings.

## Which model

| Name | Made from | Good for |
|---|---|---|
| **Wake** (default) | DuneMASt3R small, fine-tuned | Walking around rooms |
| **Dozing** | The same, smaller pictures | Quickest updates, less detail |
| **Lucid** | The same, larger pictures | Finer detail, about half the speed |
| **Dreaming** | DuneMASt3R base, fine-tuned | Steadier shapes. Walk slowly |
| **Null** (Mac only) | Full MASt3R, fine-tuned | The most exact and the slowest |
| **Sleepwalk**, beta (Mac only) | Wake, trained further | Corridors and places full of gaps, such as railings and shelves |
| Small (Mac only) | DuneMASt3R small, original | Exact paths in long corridors |

### What fine-tuning changed

Wake's small model was trained for 1,200 more steps, in three rounds, on [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) and [ETH3D SLAM](https://www.eth3d.net) recordings, then blended with the original (75% to 25%). These tests use places it was never trained on.

| | Original | Fine-tuned |
|---|---|---|
| Depth error, two real rooms | 5.1% | 2.7% |
| Camera turn error, two real rooms | 2.6° | 1.1° |
| Path error in the app, office (7.8 m) | 19 cm | 7 cm |
| Path error in the app, cabinet (5.6 m) | 16 cm | 10 cm |
| Path error, computer-made corridor (27.5 m) | **8 cm** | 41 cm |

It learned from room-sized recordings, so the original is still better in the long corridor. The two test rooms come from the same collection as part of the training data, filmed with similar cameras. These path tests are single runs.

On a longer, harder real walk (14.4 m) results swing from run to run: in repeated runs Wake lost its place between 7% and 65% of the time. An earlier version of this page said 6%, which was one lucky run.

### Dreaming

The base model was trained for 750 steps on the same recordings plus 14 computer-made corridors and places full of gaps. Scores are for places it was never trained on, and the app was run twice per recording.

| | Original | Fine-tuned |
|---|---|---|
| Depth error, real office and cabinet, upright pictures | 1.8%, 2.0% | 2.0%, 1.7% |
| Depth error, two new corridors | 1.6%, 2.2% | 1.4%, 1.6% |
| Wrong points beside openings, two new corridors | 49%, 50% | 26%, 27% |
| Path error in the app, hallway | 24 cm, 16 cm | 12 cm, 11 cm |
| Path error in the app, cabinet | 34 cm, 31 cm | 13 cm, 13 cm |
| Path error in the app, office | 3.1 cm, 3.1 cm | 3.0 cm, 2.7 cm |

Both versions still lost their place for 13 to 18% of the cabinet recording.

### Null

Full MASt3R was trained for 510 steps on the same places. On its own the result judged camera movement worse than the original, so Null is a blend: 30% new, 70% original. Scores are for places it was never trained on, which were also used to pick the blend. The app was run twice per recording.

| | Original | Null |
|---|---|---|
| Depth error, place full of gaps | 3.4% | 2.6% |
| Depth error, real office, sideways and upright pictures | 1.7%, 1.5% | 1.6%, 1.4% |
| Depth error, cabinet, upright pictures | 1.8% | 1.6% |
| Camera movement error, hallway | 1.5% | 2.4% |
| Typical surface error in the app, hallway | 3.8 cm, 3.0 cm | 2.4 cm, 2.5 cm |
| Path error in the app, hallway | 6.9 cm, 5.4 cm | 5.1 cm, 4.7 cm |
| Path error in the app, office | 2.5 cm, 2.8 cm | 2.4 cm, 3.4 cm |
| Path error in the app, cabinet | 5.2 cm, 2.4 cm | 5.2 cm, 5.5 cm |

Both lose their place for about a third of the cabinet recording, because they see fewer views per second.

### Sleepwalk: corridors and gaps

Two more rounds, 1,650 steps in all, added 14 computer-made places with exact depth: long corridors, railings, open shelves, window openings, table legs and plants. Tested on places it never trained on, with the app run twice per recording:

| | Wake | Sleepwalk |
|---|---|---|
| Depth error, long hallway | 2.7% | 2.0% |
| Depth error, place full of gaps | 5.2% | 3.0% |
| Points beside an opening that are wrong, new corridor | 46% | 36% |
| Path error in the app, hallway | 37 cm, 41 cm | 20 cm, 21 cm |
| Path error in the app, office | 7.6 cm, 7.5 cm | 6.8 cm, 6.3 cm |
| Path error in the app, cabinet | 15 cm, 14 cm | 22 cm, 24 cm |
| Path error in the app, longer real walk (14.4 m) | 79 cm, 185 cm | 124 cm, 180 cm |

It is not the default because of the cabinet recording. A half-and-half blend of the two was tested as well and was still slightly worse there. In the long hallway the original Small still follows the path best (8 cm, one run).

### Wake Nap: a compact version on Hugging Face

[Wake Nap](https://huggingface.co/C0derNoobie/wake-nap) is an 18 MB cut-down version of Wake's fine-tuning, with a short script that turns two photos into a 3D point cloud. The weights are open for non-commercial use.

### Speed and memory

Measured on an M1 with 16 GB. "Update" is one new view: encode plus decode, on its own.

| Model | Input | Update | Peak model memory | Camera step error |
|---|---|---|---|---|
| DuneMASt3R small, original or fine-tuned | 336×252 | 0.26 s | 1.6 GB | 1.2°, 6.5 cm |
| DuneMASt3R base | 448×336 | 0.53 s | 2.3 GB | 0.6°, 7.6 cm |
| MASt3R ViT-Large | 512×384 | 0.84 s | 2.8 GB | 0.15°, 1.7 cm |
| StreamVGGT, ported to the Mac | 336×252 | 0.75 s, rising to 1.8 s after 39 frames | 2.5 GB, rising to 4.1 GB | lost its position at the first corner |

StreamVGGT's memory is the reason it is not in the app: it grows with every frame. Base and full see fewer views per second, so they lose track more easily. Walk more slowly with them.

### Larger models, for the finished surface

These see several photos at once. They are too slow for live use on an M1, so they were tested for measuring the depth again afterwards. Depth error is on the rendered corridor.

| Model | Result |
|---|---|
| **VGGT-1B**, ported to MLX | 0.7% depth error against 2.6% for DuneMASt3R small. 3 GB. This is **Best quality**. |
| MapAnything | 2.2 to 2.4% depth error, 7 GB. Its finished surface was no better than Wake's own. Not used. |
| MASt3R-SLAM | Its idea of moving all views together until they agree is used here, written new for Wake and working with any of the models. |
| VGGT-Ω, Argus | Not tested: the weights need an accepted agreement. |
| CUT3R, TTT3R, MUSt3R | Not tested: the official weights could not be downloaded in reasonable time. |
| S-MUSt3R, QuantVGGT, Spann3R | Not tested: no public code found, made for NVIDIA cards, and not tried. |

| Finished surface on the 46 m walk | Typical error | One in ten is worse than |
|---|---|---|
| Fused, before lining up the views | 6.0 cm | 17 cm |
| **Realistic** | 4.7 cm | 10 cm |
| **Best quality** | 3.1 cm | 9 cm |

**Fast** and **Base HD** are the small and base models at a lower and a higher picture size. The table's accuracy numbers come from an earlier test scene.

With the small model on a rendered 46 m walk through a gallery corridor, where the true path is known:

- tracking was never lost, and the finished path was off by 10 cm on average (RMS)
- the median surface point was 4.6 cm from the true surface, and one in ten was over 11 cm off
- in a harder scene with fewer clear features, the same numbers were roughly 20 to 60 cm for the path and 17 to 20 cm for surfaces
- the view ran at 60 fps while mapping. New geometry arrives about 1 to 3 times a second, and on the website about every 0.7 s.

These numbers come from rendered video with even light and textured walls. Blank walls, mirrors, glass, darkness and fast turns are harder, and tracking can get lost there. Point the phone back at something it has already seen. Sizes are estimates, not measurements.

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
- `wake/fuse.py` makes the finished surface: it lines the views up, fuses their depth in a sparse voxel grid, and picks a photo for every part. `wake/depth.py` is VGGT's depth network in MLX.
- `wake/server.py` serves the viewer to this Mac only, and the camera page to the phone behind a random key.
- `wake/web/` is the viewer and the camera page. Points are drawn as small discs lying on their surface.

- `wake/web/nn.js` runs the same network in the browser with WebGPU, and `worker.js` runs the same engine with Pyodide.
- `wake/web/pano.js` draws and joins the round views. `wake/gallery.py` is the gallery and its picture check.
- `wake/web/replay.js` plays the sound and keeps the recording. `tools/add_sound.py` made the footsteps in the test walk, which is computer-made too.
- `mac/build.sh` makes the Mac app and the DMG.

## What leaves your devices

- **Website:** the phone's video and sound go to your computer over an encrypted direct connection. A public [PeerJS](https://peerjs.com) server introduces the two devices and sees their network addresses, not the video or sound. Screen share works the same way.
- **Mac app and local server:** the video and sound stay on your Wi-Fi, and are not written to disk unless you save the world.
- **Half Awake:** place names you search go to OpenStreetMap's Nominatim, and the pictures come from [Panoramax](https://panoramax.fr). Coverage is best in France, Belgium and the Netherlands.

## The gallery

The gallery runs on your own Mac, for the people you give the link to. There is no public one yet. Every picture is checked on the Mac by two small AI models before anything is saved. A picture that fails the check for nudity, gore, weapons or hate symbols is never written to disk. If the check can't run, nothing is accepted. Reported pictures are hidden at once.

The check makes mistakes in both directions, so look at what people share before opening a gallery to strangers.

## Licences

The people detector (`wake/people.onnx`) is torchvision's LRASPP MobileNetV3, BSD 3-Clause, by the PyTorch contributors.

The model weights download from their authors and are not in this repository. [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) by Meta is **CC BY-NC 4.0**, the other mapping models are **CC BY-NC-SA 4.0: non-commercial use only**. [MASt3R](https://github.com/naver/mast3r) and [DUNE](https://github.com/naver/dune) are by Naver Labs Europe, mlx-mast3r is Apache-2.0. three.js, PeerJS and CLIP are MIT, and the picture check's other model, [vit-base-nsfw-detector](https://huggingface.co/AdamCodd/vit-base-nsfw-detector), is Apache-2.0. Street pictures belong to their Panoramax contributors, who are named in the viewer.

Wake's [fine-tuned model](https://github.com/henrythebaby1-ops/wake/releases/tag/models-1) is a change to Naver's DuneMASt3R and keeps its licence, CC BY-NC-SA 4.0. It was trained on TUM RGB-D (CC BY 4.0) and ETH3D SLAM (CC BY-NC-SA 4.0). Polish uses NVIDIA's [Difix](https://huggingface.co/nvidia/difix), for non-commercial research and evaluation only. The fonts are Source Sans 3 and IBM Plex Mono (SIL Open Font License).

Guess missing uses [LaMa](https://github.com/advimman/lama) (Apache 2.0). Insomnia uses [TripoSR](https://github.com/VAST-AI-Research/TripoSR) (MIT), [IS-Net](https://github.com/xuebinqin/DIS) (Apache 2.0), [Qwen3.5-4B](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) (Apache 2.0) and [Manifold](https://github.com/elalish/manifold) (Apache 2.0).

The website serves browser versions of the small and base models under the same non-commercial licence.
