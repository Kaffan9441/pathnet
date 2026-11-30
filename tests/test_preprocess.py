"""Tests for the preprocessing cache (synthetic frames only, no real video)."""

import numpy as np
import pytest

from pathnet.preprocess import (
    CACHE_NAME,
    CROP_BOTTOM,
    CROP_LEFT,
    CROP_RIGHT,
    CROP_TOP,
    OUT_H,
    OUT_W,
    cache_is_valid,
    crop_resize,
    full_to_crop,
    preprocess_segment,
)

FULL_H, FULL_W = 874, 1164


def fake_frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(FULL_H, FULL_W, 3), dtype=np.uint8) for _ in range(n)]


def make_segment(tmp_path, n_times):
    """A segment folder with global_pose/frame_times for n_times frames."""
    pose = tmp_path / "global_pose"
    pose.mkdir()
    with open(pose / "frame_times", "wb") as f:  # comma2k19 style: .npy data, no extension
        np.save(f, np.arange(n_times) / 20.0)
    return tmp_path


# --- crop and resize -----------------------------------------------------------

def test_crop_box_constants():
    assert (CROP_BOTTOM - CROP_TOP, CROP_RIGHT - CROP_LEFT) == (512, 1024)
    assert (CROP_LEFT + CROP_RIGHT) / 2 == 582  # centred on the principal point column
    assert (OUT_W, OUT_H) == (256, 128)


def test_crop_resize_shape_and_dtype():
    out = crop_resize(fake_frames(1)[0])
    assert out.shape == (128, 256, 3)
    assert out.dtype == np.uint8


def test_crop_keeps_exactly_the_box():
    inside = np.zeros((FULL_H, FULL_W, 3), np.uint8)
    inside[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT] = 255
    assert np.all(crop_resize(inside) == 255)  # nothing from outside leaks in

    outside = 255 - inside
    assert np.all(crop_resize(outside) == 0)  # nothing from inside is lost


def test_crop_keeps_colour_channels_in_order():
    frame = np.zeros((FULL_H, FULL_W, 3), np.uint8)
    frame[..., 0] = 200  # R
    frame[..., 2] = 50  # B
    out = crop_resize(frame)
    assert (out[..., 0].min(), out[..., 1].max(), out[..., 2].min()) == (200, 0, 50)


def test_crop_resize_rejects_wrong_size():
    with pytest.raises(ValueError):
        crop_resize(np.zeros((480, 640, 3), np.uint8))


def test_full_to_crop_maps_box_corners_and_centre():
    uv = np.array([[CROP_LEFT, CROP_TOP], [CROP_RIGHT, CROP_BOTTOM], [582.0, 437.0]])
    np.testing.assert_allclose(full_to_crop(uv), [[0, 0], [256, 128], [128, 59.25]])


# --- preprocess_segment: saving, frame-count check, skip-if-done ----------------

def test_saves_cache_that_loads_with_mmap(tmp_path):
    seg = make_segment(tmp_path, 6)
    frames = fake_frames(6)

    status = preprocess_segment(seg, frame_source=iter(frames))

    assert status == "done"
    cache = np.load(seg / CACHE_NAME, mmap_mode="r")
    assert cache.shape == (6, 128, 256, 3) and cache.dtype == np.uint8
    np.testing.assert_array_equal(cache[3], crop_resize(frames[3]))
    assert cache_is_valid(seg)
    assert [p.name for p in seg.iterdir() if p.is_file()] == [CACHE_NAME]  # no temp file left


@pytest.mark.parametrize("n_decoded", [5, 7])
def test_frame_count_mismatch_is_skipped(tmp_path, n_decoded):
    seg = make_segment(tmp_path, 6)

    status = preprocess_segment(seg, frame_source=iter(fake_frames(n_decoded)))

    assert status.startswith("skipped: frame count")
    assert not any(p.is_file() for p in seg.iterdir())  # nothing saved, no temp file
    assert not cache_is_valid(seg)


def test_valid_cache_is_not_rebuilt(tmp_path):
    seg = make_segment(tmp_path, 4)
    preprocess_segment(seg, frame_source=iter(fake_frames(4)))

    def must_not_decode():
        raise AssertionError("decoded a segment that was already cached")
        yield

    assert preprocess_segment(seg, frame_source=must_not_decode()) == "exists"


@pytest.mark.parametrize(
    "bad_cache",
    [
        np.zeros((3, 128, 256, 3), np.uint8),  # wrong frame count
        np.zeros((4, 64, 128, 3), np.uint8),  # wrong size
        np.zeros((4, 128, 256, 3), np.float32),  # wrong dtype
        b"half-written junk",  # not an .npy at all
    ],
)
def test_invalid_cache_is_rebuilt(tmp_path, bad_cache):
    seg = make_segment(tmp_path, 4)
    path = seg / CACHE_NAME
    if isinstance(bad_cache, bytes):
        path.write_bytes(bad_cache)
    else:
        np.save(path, bad_cache)
    assert not cache_is_valid(seg)

    assert preprocess_segment(seg, frame_source=iter(fake_frames(4))) == "done"
    assert cache_is_valid(seg)


def test_missing_cache_is_not_valid(tmp_path):
    assert not cache_is_valid(make_segment(tmp_path, 4))
