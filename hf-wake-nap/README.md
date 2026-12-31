---
license: cc-by-nc-sa-4.0
library_name: mlx
base_model: Aedelon/dunemast3r-models-fp16
base_model_relation: adapter
pipeline_tag: image-to-3d
tags:
- mlx
- 3d-reconstruction
- mast3r
- dune
- lora
- depth
---

# Wake Nap

Two photos of the same place in, one coloured 3D point cloud out. Wake Nap is an 18 MB add-on that fine-tunes DuneMASt3R small for phone-style video of rooms. It is the compact, less exact sibling of the model inside [Wake](https://github.com/henrythebaby1-ops/wake), an app that turns a phone's camera into a live 3D world.

## Try it

You need a Mac with Apple silicon.

```bash
pip install mlx numpy opencv-python huggingface_hub git+https://github.com/Aedelon/mlx-mast3r
hf download C0derNoobie/wake-nap --local-dir wake-nap
python wake-nap/wake_nap.py photo1.jpg photo2.jpg room.ply
```

Take the two photos from slightly different spots, the same way up. The first run also downloads the original model. Open `room.ply` in Blender or MeshLab.

## Results

Measured on two real rooms it was never trained on (56 photo pairs, sideways and upright). Lower is better.

| | Original | Wake Nap | Full Wake model |
|---|---|---|---|
| Download on top of the original | – | 18 MB | 192 MB |
| Depth error | 5.1% | 2.6% | 2.7% |
| Camera turn error | 2.6° | 1.5° | 1.1° |
| Error in the second photo's points | 10.5% | 4.7% | 4.5% |

The test rooms come from the same collection as part of the training data, filmed with similar cameras, so expect less gain on very different footage.

## Limits

- It learned from room-sized places. The full model it is cut from follows long corridors less exactly than the original does.
- Blank walls, glass, mirrors and dim light give rough results.
- Sizes are relative, not real metres.
- It gives 3D points for a pair of photos. Joining many photos into one world is what the Wake app does.

## How it was made

The decoder and output heads of DuneMASt3R small were trained for 1,200 steps on recordings with measured depth, blended 75% with the original, and the change was squeezed to rank 16. The encoder is untouched.

**Trained on:** [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (CC BY 4.0) and [ETH3D SLAM](https://www.eth3d.net) (CC BY-NC-SA 4.0).

**Built on:** [DUNE](https://github.com/naver/dune) and [MASt3R](https://github.com/naver/mast3r) by NAVER LABS Europe, in the MLX conversion by [Aedelon](https://huggingface.co/Aedelon/dunemast3r-models-fp16).

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), inherited from the original model. You can use, change and share it for non-commercial purposes if you credit NAVER LABS Europe and keep the same license. That makes it open weights, not open source in the strict sense.
