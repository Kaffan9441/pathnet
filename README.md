# pathnet

**Camera-only trajectory prediction from real driving video.** Given the last second of dashcam frames, pathnet predicts where the car will drive over the next 3 seconds: several candidate paths, each with a confidence.

> Status: in progress (v1). Results, demo video and numbers will appear here as they land.

## What v1 does

| Feature | What it shows |
| --- | --- |
| **Self-supervised labels** | Training answers come from where the recorded car actually drove next (fused GNSS/IMU poses). No hand labelling. |
| **Temporal model** | Sees ~1 s of video, not a single photo, so it understands motion. |
| **Multiple paths + confidence** | Predicts several possible paths and how likely each is, instead of one averaged (and possibly dangerous) answer. |
| **Real time** | TensorRT FP16 on an RTX 3060 Ti (8 GB), timed end to end against a 50 ms (20 FPS) budget. |
| **Failure mining** | Automatically finds the worst-predicted clips and breaks error down by situation (curves, speed). |

Every result is measured on drives the model never trained on, and compared against a "keep driving straight at current speed" baseline.

## Progress

**Training labels from real driving.** For every frame, the path the car actually drove over the next 3 s (green) is computed from its recorded GPS/IMU poses and projected into the camera. These are the answers the model learns from. Below: the sharpest curve in chunk 1, at night.

![True future path through a night-time curve](docs/images/step2_curve_f0655.jpg)

Nine frames from three drives (curve, highway, slow traffic):

![True future paths on nine frames](docs/images/step2_grid.jpg)

**Camera projection check.** A straight 3–30 m path drawn with the camera model, before any real labels:

![Straight path projected onto a frame](docs/images/step1_straight_path.jpg)

## Scope, honestly

- Data: [comma2k19](https://github.com/commaai/comma2k19), 33 hours of **highway** driving in California. v1 claims highway path prediction, nothing more.
- Not a driving system. Nothing here controls a vehicle.

## Setup

Built on Ubuntu 24.04 in WSL2 with an RTX 3060 Ti (8 GB), using [uv](https://docs.astral.sh/uv/) and Python 3.11:

```bash
uv sync          # Python 3.11, PyTorch (CUDA 13.0) and dependencies
uv run pytest
```

## Repo layout

```
docs/design.md        v1 design: goals, non-goals, approach
docs/build-steps.md   the build, one step at a time
docs/images/          selected result images
src/pathnet/          the code
tests/                tests (written before the code they check)
scripts/              runnable scripts (e.g. draw_path.py)
data/                 local datasets (not committed)
```

## Roadmap

v2+: own Ontario dashcam test set · data-engine retraining loop · real time on Jetson / Apple Silicon · closed-loop driving in CARLA · bird's-eye view.

## License

MIT
