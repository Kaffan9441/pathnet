import numpy as np
import pytest

from pathnet.samples import is_plausible, motion, segment_samples, usable_frames


def yaw_quat(theta):
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])


def test_usable_frames_need_past_and_future():
    now = usable_frames(np.arange(1200) / 20)
    assert now[0] == 16 and now[-1] == 1139 and len(now) == 1124


def test_dropped_frame_removes_every_window_that_contains_it():
    times = np.arange(1200) / 20
    times[600:] += 0.05  # one frame missing between 599 and 600
    now = usable_frames(times)
    assert 539 in now and 540 not in now  # 540 + 60 crosses the gap
    assert 615 not in now and 616 in now  # 616 - 16 = 600 does not


def test_speed_uses_only_the_past():
    # 10 m/s, then an instant jump to 20 m/s at frame 100.
    step = np.where(np.arange(299) < 100, 10.0, 20.0) / 20
    x = np.concatenate([[0], np.cumsum(step)])
    positions = np.stack([x, 0 * x, 0 * x], axis=1)
    speed, _ = motion(positions, np.tile(yaw_quat(0.0), (300, 1)), np.array([100, 104]))
    np.testing.assert_allclose(speed, [10.0, 20.0])


def test_turn_rate_is_positive_to_the_right():
    heading = 0.1 * np.arange(300) / 20  # north towards east = right turn, 0.1 rad/s
    _, rate = motion(np.zeros((300, 3)), np.array([yaw_quat(h) for h in heading]), np.arange(16, 200))
    np.testing.assert_allclose(rate, 0.1, atol=1e-6)


def test_segment_samples_match_the_drive(tmp_path):
    n = 200
    (tmp_path / "global_pose").mkdir()
    positions = np.stack([np.arange(n) * 0.5, np.zeros(n), np.zeros(n)], axis=1)  # 10 m/s north
    for name, arr in [("frame_times", np.arange(n) / 20), ("frame_positions", positions),
                      ("frame_orientations", np.tile(yaw_quat(0.0), (n, 1)))]:
        with open(tmp_path / "global_pose" / name, "wb") as f:
            np.save(f, arr)
    s = segment_samples(tmp_path)
    assert s["frame"][0] == 16 and len(s["frame"]) == n - 76
    np.testing.assert_allclose(s["path"][0, :, 0], np.arange(1, 31), atol=1e-5)
    np.testing.assert_allclose(s["speed"], 10.0, atol=1e-5)

    np.savez(tmp_path / "labels.npz", frames=np.arange(5, 145), paths=np.zeros((140, 30, 3)))
    with pytest.raises(ValueError, match="does not match"):
        segment_samples(tmp_path)


def test_broken_recordings_are_dropped():
    good = np.stack([np.arange(1, 31) * 3.0, np.zeros(30)], axis=1)  # 30 m/s
    jump, missing = good.copy(), good.copy()
    jump[10:, 0] += 50  # the position leaps 50 m in 0.1 s
    missing[5, 1] = np.nan
    history = np.tile([30.0, 0.0], (5, 4, 1))
    history[3, 0, 0] = 200.0
    history[4, 2, 1] = np.inf
    assert is_plausible(np.stack([good, jump, missing, good, good]), history).tolist() == [True] + [False] * 4
