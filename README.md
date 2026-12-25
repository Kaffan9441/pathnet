# pathnet

**Camera-only trajectory prediction from real driving video.** Given the last second of dashcam frames, pathnet predicts where the car will drive over the next 3 seconds: several candidate paths, each with a confidence.

![pathnet on two held-out drives](docs/images/demo.gif)

Blue: the predicted path. Green: where the car really went. First a highway curve it gets right, then one of its worst moments: the car turns left at a junction and the model expects it to go straight.

## Result

Scored once, on 18 drives over road that no training drive comes within 300 m of (10,998 moving examples, average error over 3 s in metres, lower is better):

| | total | along the road | sideways |
| --- | ---: | ---: | ---: |
| **pathnet, video only** | **1.11** | **1.02** | **0.24** |
| *Small network with no camera, told the car's speed* | 0.62 | 0.19 | 0.54 |
| *Keep turning at the same rate, told the car's speed* | 1.02 | 0.34 | 0.83 |
| *Straight, told the car's speed* | 1.31 | 0.35 | 1.14 |
| *Straight, at the average speed* | 15.60 | 15.55 | 0.67 |

- **Steering is where the camera helps.** pathnet's sideways error is less than half that of the network without a camera.
- **Speed is where it loses.** The other models are told the car's speed. pathnet has to work it out from pixels, and that is nearly all of its error.
- **Sharp curves are its weak spot:** 1.02 m sideways, against 0.63 m without a camera.
- **Its confidence scores are weak.** On validation each of the five paths is the closest one 17 to 22% of the time, but the model picks the same path 95% of the time. Always picking the closest would cut the test error from 1.11 to 0.49 m.

Full report: [results/test_geographic-all.md](results/test_geographic-all.md).

### Speed

Milliseconds per frame on an RTX 3060 Ti, one frame at a time, 600 frames. "Whole frame" includes decoding the video, cropping, the network and drawing.

| | network | whole frame | slowest 1 in 100 |
| --- | ---: | ---: | ---: |
| PyTorch, FP32 | 9.9 | 17.9 | 26.9 |
| ONNX Runtime, FP32 | 6.7 | 14.7 | 23.6 |
| TensorRT, FP16 | 4.2 | 12.4 | 21.2 |

Plain PyTorch is already fast enough, so TensorRT only adds room. Its paths move by up to 0.18 m from PyTorch's. All six variants: [results/timing_rtx-3060-ti.md](results/timing_rtx-3060-ti.md).

## How it got there

1. **The first design had learned the route, not how to drive it.** On validation it was 0.21 m off sideways on roads it had trained on and 1.25 m off on new ones. That is why designs are now compared on road that was held out, not only on drives that were.
2. **It also couldn't see speed.** Each frame was encoded alone. In a small test on one clip played at half, normal and 1.5 times speed, it answered about 30 m/s every time. Encoding frames in pairs fixed that on the same clip.
3. **Pairs and speed training cut the average error on new road by about half** (4.56 to 2.19 m on validation).
4. **Strong augmentation made it worse** (2.75 m), so it was dropped.
5. **3.3 times more video of the same road improved steering** (0.44 to 0.26 m sideways on the larger validation set).

Every run, the rule for picking a winner and the one place I had to go beyond that rule are in [docs/experiments.md](docs/experiments.md).

## What it does

| Feature | What it shows | State |
| --- | --- | --- |
| **Self-supervised labels** | Training answers come from where the recorded car actually drove next (fused GNSS/IMU poses). No hand labelling. | working |
| **Temporal model** | Sees 0.8 s of video, not a single photo. | working |
| **Multiple paths + confidence** | Predicts five possible paths and a score for each, instead of one average. | working |
| **Honest evaluation** | Held-out drives on held-out road, with a winner's rule written down first and a test set scored once. Compared with four baselines, one of them a network with no camera. | working |
| **Failure mining** | Finds 20 different moments where the model is most wrong and says how. | working |
| **Real time** | About 18 ms per frame on an RTX 3060 Ti in plain PyTorch, from decoding to drawing. The budget is 50 ms (20 frames a second). | working |

## What to know before reading any number

- **The road repeats.** Two cars commute on one ~20 km road, so new drives alone would mostly test road seen in training. Two stretches of road are held out as well, 300 m away from anything used for training ([how](docs/build-steps.md#step-3b-split-by-drive-and-the-loader)).
- **It is still one road in California.** Nothing here says how it does in another place, another country or snow.
- **Some baselines are told the car's speed.** The model is not; it must work it out from the video. Two of the three beat it on average error; sideways error is the fairest test of what the camera adds.
- **This is an open-loop test.** Predictions are compared with what a human driver did. Nothing here shows how the car would behave if it followed them, because small errors would build up and change what the camera sees.

## Progress

**Training labels from real driving.** For every frame, the path the car actually drove over the next 3 s (green) is computed from its recorded GPS/IMU poses and projected into the camera. These are the answers the model learns from. Below: the sharpest curve in chunk 1, at night.

![True future path through a night-time curve](docs/images/step2_curve_f0655.jpg)

Nine frames from three drives (curve, highway, slow traffic):

![True future paths on nine frames](docs/images/step2_grid.jpg)

**Camera projection check.** A straight 3–30 m path drawn with the camera model, before any real labels:

![Straight path projected onto a frame](docs/images/step1_straight_path.jpg)

## Scope, honestly

- Data: all ten chunks of [comma2k19](https://github.com/commaai/comma2k19), about 33 hours. 15.4 hours are used for training, because held-out drives and everything near the held-out road are left out. Two cars, one ~20 km stretch of California, mostly highway. pathnet claims path prediction on roads like these, nothing more.
- Not a driving system. Nothing here controls a vehicle.

## Setup

Built on Ubuntu 24.04 in WSL2 with an RTX 3060 Ti (8 GB), using [uv](https://docs.astral.sh/uv/) and Python 3.11:

```bash
uv sync          # Python 3.11, PyTorch (CUDA 13.0) and dependencies
uv run pytest
```

With comma2k19 chunks unpacked in `~/data/comma2k19/Chunk_*`, one command does everything: preprocess, train, evaluate, mine failures, export, time and make the demo video. It can be stopped and started again.

```bash
uv run --group deploy python scripts/run_all.py --run final --split splits/geographic-all.json -- --pair-gap 2 --speed-head --change-speed 0.5
```

These are the settings of the final model (`m1b-motion-all` in the docs). It needs all ten chunks.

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
results/              the final test, scored once, and the timing
data/                 local datasets (not committed)
```

## Roadmap

v2+: own Ontario dashcam test set · data-engine retraining loop · real time on Jetson / Apple Silicon · closed-loop driving in CARLA · bird's-eye view.

## License

MIT
