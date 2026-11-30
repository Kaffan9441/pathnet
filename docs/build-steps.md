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
