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
