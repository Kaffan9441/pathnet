# Camera-only trajectory prediction, v1: design

Date: 2026-11-25 · Builder: Affan (solo) · Timebox: 2 days · Working name: `pathnet` (rename freely)

## Intent
A resume project aimed at Tesla Autopilot roles. Shows the core skills of a camera-only driving stack: learning from real driving video, handling uncertainty, running in real time, and finding failures systematically. Built as a base that later versions extend (see v2+). Affan learns each part before building it: short lesson, one-page Cornell study note, then build.

## Goals (v1)
1. Predict the car's path for the next 3 s from front-camera video alone.
2. Beat a "keep driving straight at current speed" baseline on held-out drives, by a reported margin.
3. Run end-to-end (decode, preprocess, model, draw) at 20+ FPS (under 50 ms per frame) on an RTX 3060 Ti.
4. Automatically surface the worst-predicted clips and break error down by situation.
5. A demo video: dashcam footage, predicted paths (with confidence) vs actual path, live FPS counter.

## Non-goals
- Controlling a real car, or anything presented as driving-safe.
- City driving, lanes, objects, traffic lights. The data is mostly highway, with some city streets and traffic lights at the ends of the commute.
- Multi-camera, bird's-eye view, simulator driving, custom CUDA kernels (v2+).

## Anti-goals (would make this a failure even if it runs)
- A model that does not beat the baseline but is presented as working.
- Numbers measured on drives the model trained on.
- A demo that hides failures; the worst clips are part of the story.

## Constraints
- Hardware: RTX 3060 Ti (8 GB) for training and inference; Macs for reading and writing.
- Setup: Ubuntu 24.04 in WSL2 on Windows (11 GB RAM for WSL); code and data live in the Linux filesystem, not /mnt/c.
- 8 GB of GPU memory limits batch size and image size; plan on mixed precision and modest input resolution.
- Data: comma2k19 (MIT license). The whole dataset is 33 h in 2019 one-minute segments, split into ~10 GB chunks. v1 uses chunks 1-3: 584 segments, 9.7 h, of which 438 segments (7.3 h) are for training. That is two cars on one ~18 km stretch of road.
- Two days, solo, AI writes most code; Affan must understand and be able to explain every part.

## Approaches considered
- **A. Single-frame regressor predicting one path.** Simplest; fits easily. Too close to a class project.
- **B. Temporal multi-hypothesis model + real-time export + failure mining (chosen).** Adds the four features Tesla cares about while staying trainable on one 3060 Ti in hours.
- **C. Simulator closed-loop driving (CARLA).** Most impressive, but needs a different data and training setup; not a 2-day job. Becomes v3.

## Design
- **Labels (self-supervised):** for each frame at time t, take the car's recorded global poses for t..t+3 s, transform into the camera frame at t, resample to 30 points. No human labels.
- **Splits:** by whole drive (route, e.g. `b0c9d2329ad1606b|2018-07-27--06-50-48`), never by segment or frame. All one-minute segments of a drive go to the same split: neighbouring segments share road, weather, light and traffic, so splitting a drive across train and test would leak and inflate the test score.
- **Input:** 5 frames covering the last 0.8 s (frames i-16, i-12, i-8, i-4, i), cropped to 256 x 128.
- **Model:** pretrained image backbone (e.g. EfficientNet/RegNet class) per frame, temporal fusion (two 1D convolutions), head outputting K=3–5 paths (30 x,y points each) + K confidences. Interface is swappable.
- **Loss:** winner-takes-all on the closest path (L1/L2) + cross-entropy on which path was closest.
- **Metrics:** average displacement error, error at 1/2/3 s, for the best path and the most-confident path; same for the baseline. Sliced by curvature and speed bins.
- **Failure mining:** rank held-out clips by error; export the top 20 with overlays.
- **Real time:** ONNX export, TensorRT FP16; time each stage; report against 50 ms budget.
- **Visualization:** project 3D path points into the image with the camera intrinsics; predicted paths blue (opacity = confidence), actual green.

## Cut order if time runs short
1. Multiple paths, then 2. situation slices. Keep real time and temporal input.

## Left to the builder
Exact backbone, frame count and rate, image size, training schedule; repo layout; data loader caching format.

## v2+ (not now)
Own Ontario dashcam test set; data-engine retraining loop; Jetson / Apple Silicon real time with custom kernels; CARLA closed-loop driving; bird's-eye view.
