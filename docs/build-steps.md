# Build steps

One step at a time. Each step: learn the concept (see `notes/`), write the tests, then the code, then check the "done when" box.

---

## Step 0: Set up the RTX 3060 Ti machine

1. Update the NVIDIA driver (GeForce Experience or nvidia.com). Check with `nvidia-smi`; it should list the RTX 3060 Ti.
2. Install Git, Python 3.11 and [uv](https://docs.astral.sh/uv/).
3. Clone the repo: `git clone https://github.com/Kaffan9441/pathnet && cd pathnet`
4. Create the environment and install PyTorch with CUDA (pick the command for your CUDA version at pytorch.org), plus: `numpy opencv-python av pytest`.
5. Check the GPU from Python:
   ```python
   import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
   ```

**Done when:** that prints `True NVIDIA GeForce RTX 3060 Ti`.

---

## Step 1: Project a path onto a real frame

Concept: `notes/` Module 1, Chunk 2 (camera projection).

### Files

- `src/pathnet/geometry.py`
  - Camera constants for the comma EON road camera: image 1164 x 874 px, focal length 910 px, principal point (582, 437). Camera height above the road about 1.22 m.
  - `device_to_camera(points)`: convert N x 3 points from the device frame (x forward, y right, z down) to the camera frame (X right, Y down, Z forward): `X = y, Y = z, Z = x`.
  - `project(points_cam)`: `u = f * X / Z + cx`, `v = f * Y / Z + cy`. Return pixels plus a mask that is False for points at or behind the camera (Z <= 0.1 m).
- `tests/test_geometry.py` (write first)
  - A point straight ahead (X = 0) projects to u = cx at 5 m, 20 m and 200 m.
  - Worked examples: road point 1.5 m right, 1.22 m down, at 20 m projects to about (650, 492); at 40 m about (616, 465).
  - A farther point lands closer to the image centre than a nearer one.
  - `device_to_camera` maps (x=10, y=2, z=1) to (X=2, Y=1, Z=10).
  - Points behind the camera are masked out.
- `scripts/draw_path.py`
  - Read the first frame of a comma2k19 segment's `video.hevc` (PyAV or ffmpeg).
  - Build a straight path: 30 points from 3 m to 30 m ahead, y = 0, z = camera height (on the road).
  - Project it and draw it as a polyline, save `outputs/step1_straight_path.png`.
  - Sample data: the comma2k19 GitHub repo includes an example segment, or use chunk 1 once downloaded.

**Done when:** `pytest` passes, and the saved image shows a line starting near the bottom centre and narrowing up toward the horizon along the road.

**Expected imperfection:** the real camera is slightly tilted relative to the road, so the line may sit a little off. That is fixed with the camera calibration in the labels step; note how far off it is.

---

## Step 2: Labels from recorded poses

Concept: `notes/` Module 1, Chunk 3 (turning GPS positions into training answers).

Why: every frame needs a correct answer to learn from. The car's real next 3 seconds, taken from its recorded poses, is that answer, and it costs nothing to label.

### Data

Each comma2k19 segment folder has `global_pose/`: `frame_times` (seconds), `frame_positions` (N x 3, metres, Earth-centred frame) and `frame_orientations` (N x 4 quaternions, the device's orientation in that frame). Video runs at 20 frames per second.

### Files

- `src/pathnet/labels.py`
  - `quat_to_rotation(q)`: quaternion to 3 x 3 rotation matrix (device to Earth frame). The comma2k19 repo's `utils/orientation.py` shows its quaternion convention; match it.
  - `future_path(positions, orientations, i, horizon_s=3.0, n_points=30, fps=20)`: for frame `i`, take the positions 0.1 s, 0.2 s ... 3.0 s ahead, subtract the position at `i` (shift), rotate by the inverse of the orientation at `i` (rotate), return 30 x 3 points in the device frame (x forward, y right, z down).
  - `valid_frames(n_frames, horizon_s=3.0, fps=20)`: indices with a complete 3 s future (skip the last 60 frames).
  - `segment_labels(segment_dir)`: labels for every valid frame of a segment, saved as one `.npz` next to the data (never committed).
- `tests/test_labels.py` (write first, synthetic data only)
  - Identity orientation, car moving straight along +x at 10 m/s: labels are (1, 0, 0), (2, 0, 0) ... (30, 0, 0).
  - Same motion, car rotated 90 degrees to face another axis: labels still come out as straight ahead.
  - The worked example: facing north, a point 5 m north and 2 m east gives x = 5, y = 2.
  - A car driving a gentle circle produces labels that curve consistently to one side.
  - `valid_frames` drops exactly the last 60 frames of a 1200-frame segment.
- `scripts/draw_labels.py`
  - For 3 segments of chunk 1, including one with a clear curve, draw the true future path (green, on the road: add the camera height to z) on 3 frames each. Save `outputs/step2_*.png`.
  - Print how far the green line's start sits from the image centre column. If the camera is turned or tilted relative to the car, check whether comma2k19 includes calibration (roll, pitch, yaw) and apply it in `geometry.py`; otherwise record the measured offset in this file.

**Done when:** `pytest` passes, and in the saved images the green line follows the lane the car actually drove, including through the curve.

### Measured (chunk 1)

> Chunk 3 was recorded with a second car whose camera is mounted differently. The angles below are for the first car only. See "Camera angles" in Step 3B.

- comma2k19 has no separate camera calibration. It does not need one for labels: the recorded poses are of the camera itself (README: "global poses of camera", axes forward, right, down), so labels are already in the camera's own frame, tilt included. No change to `geometry.py`.
- Direction of travel as seen by the camera (median over 25,383 moving, near-straight frames, first 0.5 s of each path): **yaw +0.6°** (motion appears slightly right) and **pitch +3.6°** (motion appears to go up, i.e. the camera points about 3.6° down).
- Consequence: the "keep driving straight" baseline must go straight along the direction of travel, not along the camera's x axis. At 90 m, 3.6° is about 5.7 m of error.
- Small approximation: `draw_labels.py` puts the road 1.22 m along the camera's z axis, which is 3.6° off true vertical (about 8 cm error), invisible in the images.

---

## Step 3A: Preprocessing cache

Why: decoding HEVC video is slow (the whole 1164 x 874 frame must be rebuilt from compressed data). Training reads every frame many times, so we decode each segment once, keep only the road band at a small size, and save it as a plain array that loads instantly. Step 3B (drive split + PyTorch loader) builds on this.

### Crop and size (single source: `src/pathnet/preprocess.py`)

| Constant | Value | Meaning |
| --- | --- | --- |
| `CROP_TOP`, `CROP_BOTTOM` | 200, 712 | rows kept (512 rows; horizon is near v = 380) |
| `CROP_LEFT`, `CROP_RIGHT` | 70, 1094 | columns kept (1024 columns, centred on cx = 582) |
| `OUT_W`, `OUT_H` | 256, 128 | saved size: the 1024 x 512 band shrunk 4x in each direction |

To draw a path on a cached frame: project with `geometry.project` as before, then `u_crop = (u - 70) / 4`, `v_crop = (v - 200) / 4` (`preprocess.full_to_crop`).

### Files

- `src/pathnet/preprocess.py`
  - `crop_resize(frame)`: 874 x 1164 x 3 RGB uint8 -> 128 x 256 x 3 RGB uint8.
  - `cache_is_valid(segment_dir)`: the `.npy` exists, loads with `mmap_mode="r"`, is uint8 with shape (len(frame_times), 128, 256, 3).
  - `preprocess_segment(segment_dir)`: skip if the cache is valid; otherwise decode `video.hevc` once (PyAV), crop+resize each frame, and save `frames_256x128.npy` (N x 128 x 256 x 3) next to the segment in `~/data`. If the decoded frame count differs from `len(frame_times)`, log it and save nothing. Writes to a temporary file and renames it at the end, so an interrupted run never leaves a half-written cache that looks valid.
- `scripts/preprocess_chunk.py`: all segments of a chunk, several in parallel, keeping RAM under ~8 GB. Resumable: rerun to finish.
- `tests/test_preprocess.py` (synthetic data, write first): crop/resize shape and dtype, crop box content, frame-count mismatch is skipped, skip-if-done.

Never in git, never under `/mnt/c`.

**Done when:** `pytest` passes, all chunk 1 segments are cached (or listed as skipped with a reason), and `outputs/step3a_crops.png` shows crops from 3 drives including the night curve.

---

## Step 3B: Split by drive, and the loader

Why: the claim "works on drives it has never seen" is only true if no piece of a test drive was used in training.

### Files

- `src/pathnet/splits.py`: whole drives only. Drives are grouped by car and by speed, and each group gives one drive to validation and one to test, so both sides see slow traffic, fast highway and both cars.
- `src/pathnet/samples.py`: which frames can be used. A frame needs 18 frames of past (16, plus 2 so that close frames can be compared) and 60 of future with **no dropped frames** in between. Models that don't compare close frames follow the same rule, so all are scored on the same examples. Some segments have gaps in their clock; there, "60 frames later" is more than 3 s later and the label would be wrong. Paths that are not finite or imply more than 60 m/s are dropped too.
- `src/pathnet/dataset.py`: reads frames i-16, i-12, i-8, i-4 and i from the memory-mapped cache.
- `scripts/make_split.py`: writes the committed split files.
- `scripts/bench_loader.py`: examples per second from disk, without a model.

### Two split files

| | `splits/chunks1-3.json` | `splits/geographic.json` |
| --- | --- | --- |
| Held out | 6 validation and 6 test drives | the same drives, **and** two stretches of road |
| Training | 51 drives, 405 min | the same drives minus those stretches, 278 min |
| Validation / test | 66 / 70 min | 12 / 13 min |
| Question it answers | does it work on a new day and new traffic? | does it work on a road it has never seen? |

All these drives are commutes on one ~18 km road, so in the first split almost all of the validation and test road was also driven in training. A score from it must say so. In the second split, no scored frame is within 15 m of a training frame, and training stays 300 m away from the held-out stretches.

A split file never changes once a model has used it. `scripts/make_split.py` names new files after the chunks it finds (`splits/chunks1-10.json`) and only checks a file that already exists. Its `--geographic` option assumes the road of chunks 1-3, so other chunks need their own stretches chosen.

### Camera angles

Direction of travel as each camera sees it, measured on training drives:

| Car | Chunks | Yaw | Pitch |
| --- | --- | --- | --- |
| `b0c9d2329ad1606b` | 1, 2 | +0.66° | +3.66° |
| `99c94dc769b5d96e` | 3 | +0.40° | +1.80° |

Baselines and drawings use the angles of the car in question.

**Done when:** `pytest` passes and `scripts/make_split.py` says the committed file is reproduced exactly (with only chunks 1-3 in the data folder).

---

## Step 4: Baselines

Why: a number like "1 m of error" means nothing until you know what a simple rule scores.

- `src/pathnet/baseline.py`
  - `straight_known_speed`: straight along the direction of travel at the measured speed.
  - `turn_known_speed`: keeps the measured speed and turn rate.
  - `straight_typical_speed`: straight at the average training speed. Like the model, it is not told the speed.
- `src/pathnet/ego_mlp.py`: a small network that sees the last 0.8 s of measured speed and turn rate and **no image**. If the video model does not beat it anywhere, the camera is adding nothing.

The measured speed comes from the recorded GPS/motion-sensor poses, averaged over the last 0.2 s, never the future. The model has to work speed out from pixels, so the known-speed baselines have an advantage and will probably win on average error. The fair test of vision is **sideways error on curves**.

### Measured (validation drives, moving frames, average error in metres)

| | total | along the road | sideways | sideways, gentle curves |
| --- | --- | --- | --- | --- |
| straight, known speed | 1.05 | 0.59 | 0.64 | 1.23 |
| turn, known speed | 0.74 | 0.57 | 0.31 | 0.35 |
| motion only, no camera | 0.47 | 0.28 | 0.29 | 0.34 |
| straight, typical speed | 11.97 | 11.84 | 0.67 | 0.76 |

**Done when:** `scripts/evaluate.py --baselines-only` prints these.

---

## Step 5: The model

- `src/pathnet/model.py`: each frame goes through a pretrained EfficientNet-B0 and becomes 256 numbers. Two 1D convolutions over the five frames combine them. The output is 5 paths of 30 points and a score for each.
- `src/pathnet/loss.py`: **winner-takes-all**. Only the path closest to the truth is corrected (the others get 5% of the push so they cannot die). Correcting all five would make them all the same average path.

**Known behaviour:** the winner is picked by distance in metres, and most of that distance is speed. So the five paths specialise in different speeds, not in "stay" and "change lane".

**Done when:** `scripts/overfit.py` memorises a handful of examples (error falls by 90%). If it cannot, the labels, loss or gradients are broken.

---

## Step 6: Training

- `src/pathnet/training.py`, `scripts/train.py --run NAME`
  - Mixed precision; the batch is cut into smaller pieces if it does not fit in GPU memory.
  - Stop it at any time and run the same command again. It continues after the last finished epoch and ends with exactly the same model as an uninterrupted run (tested on CPU).
  - An **"epoch" here is 40,000 random examples**, not the whole training set, because neighbouring frames are nearly identical. No example repeats until all have been used.
  - Each epoch logs how often each of the five paths wins and is chosen. One path near 1.0 means the others have collapsed.
- Options to test one at a time: `--use-speed` (also give the model the measured speed; the fair match for the known-speed baselines), `--flip` (mirrored examples), `--anneal-from 5` (a softer start for winner-takes-all).

**Lesson learned:** on Windows with WSL2, filling the GPU's memory does not raise an error. The driver moves the overflow into system RAM and training slows to a crawl. Never run two jobs on the card at once. The log prints `SLOW` when the speed halves.

**Done when:** `runs/NAME/log.jsonl` has all epochs and `best.pt` exists.

---

## Step 7: Evaluation

- `src/pathnet/metrics.py`, `src/pathnet/evaluation.py`, `scripts/evaluate.py --run NAME`
  - Average error over the path, and at 1, 2 and 3 s.
  - The same error split into **along the road** (speed was wrong) and **sideways** (steering was wrong).
  - Broken down by speed, curve, drive, and whether training used that road.
- Three ways to turn five paths into a score:
  - *most confident*: the path with the highest score.
  - *safest*: the path with the lowest expected error, given all the scores. When the scores cannot decide, this is a middle path instead of an extreme one.
  - *best of K*: the closest path, chosen by looking at the answer. It shows whether a good option was on the list. **Never compare it with a baseline.**
- The rule (most confident or safest) is chosen on validation.
- **The test drives are scored once**, with `--final-test`, after every choice is made. The report goes to `results/` and is committed. While that file exists, the script refuses to score that test set again.

### For context: OP-Deepdive

[OP-Deepdive](https://arxiv.org/abs/2206.08176) trained a similar camera-only model on comma2k19. For points 10-20 m and 30-50 m ahead it reports 1.161 m and 2.335 m of error (0.180 m and 0.367 m in its second axis, which appears to be sideways). `evaluate.py` prints errors for the same distances. This is context, not a ranking: they predict 10 s instead of 3 s, use a different split (80/20), and trained for about 120 hours on 8 V100 GPUs.

**Done when:** `runs/NAME/eval_val_*.md` exists and the README quotes it.

---

## Step 8: Failure mining

- `src/pathnet/mining.py`, `scripts/mine_failures.py --run NAME`
  - 20 different moments: at most one per 15 s of a drive, so one bad corner does not fill the list.
  - Five each of: worst overall error (mostly speed), and worst sideways error on road seen in training, on new road, and on sharp curves. Known and new road are listed apart because a model can do well on the first by remembering the route.
  - `--only new-road --each 20` looks at one group in depth.
  - For each: a video clip, what went wrong in words, speed, curve, road and time of day.
- Validation drives only. Studying test failures would leak them into the next model.

**Done when:** `runs/NAME/failures/` has 20 clips, `summary.md` and `overview.jpg`.

---

## Step 9: Export and timing

- `src/pathnet/live.py`: runs one frame at a time. Each frame is encoded once and remembered for 0.8 s, so a new frame costs one pass through the backbone, not five.
- `scripts/export.py --run NAME` (after `uv sync --group deploy`)
  - Writes ONNX files in fp32 and fp16. TensorRT 11 takes its precision from the file, so an fp16 engine needs an fp16 file. The timing report's "computes_in" column is read back from the finished engine, so a row called fp16 can't quietly be fp32.
  - Times PyTorch, ONNX Runtime and TensorRT the same way on the same video: decode, crop, encode, decide, draw.
  - Checks how far each engine's paths are from plain PyTorch, in metres.

The goal is under 50 ms per frame. If plain PyTorch already manages that, TensorRT was not needed, and the report says so.

**Done when:** `runs/NAME/timing.md` lists every engine, measured on the GPU.

---

## Step 10: Demo video

- `src/pathnet/draw.py`, `src/pathnet/video.py`, `scripts/make_demo.py --run NAME`
  - One stretch per validation drive, chosen by how much the road bends, not by how well the model does.
  - Ends with the worst moment found in Step 8, and the worst one on new road.
  - The FPS counter covers decoding, crop, model and drawing, measured while the video is made.

**Done when:** `runs/NAME/demo.mp4` plays.

---

## Step 11: Everything, unattended

`scripts/run_all.py --run NAME` does Steps 3A to 10 (it uses the committed split), skips what is finished, waits if another job is using the GPU, and writes one log per stage. It never touches the test drives.

```bash
tmux new -d -s pathnet "uv run --group deploy python scripts/run_all.py --run v1"
tail -f runs/v1/logs/train.log
```

**Done when:** it ends with `finished` and no `FAILED`.
