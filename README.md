# pathnet

**Camera-only trajectory prediction from real driving video.** Given the last second of dashcam frames, pathnet predicts where the car will drive over the next 3 seconds: several candidate paths, each with a confidence.

> Status: the code for v1 is written and its tests pass on CPU. Models are being trained and compared; **results are pending** and will be added here, good or bad.

## What v1 does

| Feature | What it shows | State |
| --- | --- | --- |
| **Self-supervised labels** | Training answers come from where the recorded car actually drove next (fused GNSS/IMU poses). No hand labelling. | working |
| **Temporal model** | Sees 0.8 s of video, not a single photo. | training |
| **Multiple paths + confidence** | Predicts five possible paths and a score for each, instead of one average. | training |
| **Honest evaluation** | Whole drives held out, plus a second split where the *road* is new too. Compared with four baselines, one of them a network with no camera. | code ready, results pending |
| **Failure mining** | Finds 20 different moments where the model is most wrong and says how. | code ready, results pending |
| **Real time** | PyTorch, ONNX Runtime and TensorRT timed the same way on an RTX 3060 Ti (8 GB) against a 50 ms (20 FPS) budget. | written, not yet run on the GPU |

## What to know before reading any number

- **Most of the road repeats.** The data is two cars commuting on one ~18 km road. In the main split, only about 7% of validation and 3% of test minutes are on road that no training drive used. The [geographic split](docs/build-steps.md#step-3b-split-by-drive-and-the-loader) holds out road as well, and its score is the one that speaks for new places.
- **Some baselines are told the car's speed.** The model is not; it must work it out from the video. They will probably win on average error. Sideways error on curves is the fairest test of what the camera adds.
- **This is an open-loop test.** Predictions are compared with what a human driver did. Nothing here shows how the car would behave if it followed them, because small errors would build up and change what the camera sees.

### What the baselines score

Validation drives, moving frames, average error over 3 s in metres. These need no model:

| | total | along the road | sideways |
| --- | --- | --- | --- |
| Straight, at the measured speed | 1.05 | 0.59 | 0.64 |
| Same speed and turn rate as now (measured) | 0.74 | 0.57 | 0.31 |
| Small network on measured motion, no camera | 0.47 | 0.28 | 0.29 |
| Straight, at the average speed (not told the speed) | 11.97 | 11.84 | 0.67 |
| **pathnet v1** | pending | pending | pending |

## Progress

**Training labels from real driving.** For every frame, the path the car actually drove over the next 3 s (green) is computed from its recorded GPS/IMU poses and projected into the camera. These are the answers the model learns from. Below: the sharpest curve in chunk 1, at night.

![True future path through a night-time curve](docs/images/step2_curve_f0655.jpg)

Nine frames from three drives (curve, highway, slow traffic):

![True future paths on nine frames](docs/images/step2_grid.jpg)

**Camera projection check.** A straight 3–30 m path drawn with the camera model, before any real labels:

![Straight path projected onto a frame](docs/images/step1_straight_path.jpg)

## Scope, honestly

- Data: chunks 1-3 of [comma2k19](https://github.com/commaai/comma2k19): 584 one-minute clips (9.7 hours) from California, 438 of them (7.3 hours) for training. Mostly highway, some city streets. v1 claims path prediction on roads like these, nothing more.
- Not a driving system. Nothing here controls a vehicle.

## Setup

Built on Ubuntu 24.04 in WSL2 with an RTX 3060 Ti (8 GB), using [uv](https://docs.astral.sh/uv/) and Python 3.11:

```bash
uv sync          # Python 3.11, PyTorch (CUDA 13.0) and dependencies
uv run pytest
```

With comma2k19 chunks unpacked in `~/data/comma2k19/Chunk_*`, one command does everything: preprocess, train, evaluate, mine failures, export, time and make the demo video. It can be stopped and started again.

```bash
uv run --group deploy python scripts/run_all.py --run v1
```

[docs/build-steps.md](docs/build-steps.md) explains each step and how to run it alone.

## Repo layout

```
docs/design.md        v1 design: goals, non-goals, approach
docs/build-steps.md   the build, one step at a time
docs/images/          selected result images
src/pathnet/          the code
tests/                tests (written before the code they check)
scripts/              runnable scripts; run_all.py runs the rest
splits/               which drives (and roads) are for training, validation and test
results/              final test reports, written once
data/                 local datasets (not committed)
```

## Roadmap

v2+: own Ontario dashcam test set · data-engine retraining loop · real time on Jetson / Apple Silicon · closed-loop driving in CARLA · bird's-eye view.

## License

MIT
