import numpy as np

from pathnet.draw import BLUE, GREEN, draw_paths
from pathnet.mining import explain, find_failures, moments

T = np.arange(1, 31) * 0.1


def straight(speed):
    return np.stack([speed * T, 0 * T], axis=1)


def test_neighbouring_frames_count_as_one_failure():
    error = np.array([9.0, 8.9, 8.8, 5.0, 4.0, 1.0])
    seconds = np.array([10.0, 10.2, 24.0, 30.0, 10.0, 60.0])
    drives = np.array(["a", "a", "a", "a", "b", "a"])
    everything = np.ones(6, dtype=bool)
    assert moments(error, drives, seconds, everything, 3) == [0, 3, 4]
    assert moments(error, drives, seconds, everything, 2, taken=[0]) == [3, 4]


def test_failures_next_to_a_segment_boundary_are_still_one():
    # Second 59 of minute 3 and second 1 of minute 4 are two seconds apart.
    truth = np.tile(straight(20.0), (2, 1, 1))
    raw = {"paths": truth[:, None] + 5.0, "scores": np.ones((2, 1)), "truth": truth, "speed": np.full(2, 20.0),
           "segment": np.array([0, 1]), "frame": np.array([1130, 20]), "segments": np.array(["x/d/3", "x/d/4"])}
    assert len(find_failures(raw, "most_confident")) == 1


def test_explanations():
    assert explain(straight(25.0), straight(20.0)) == "too far ahead (expected more speed), 15.0 m"
    assert explain(straight(20.0) + [0, 2.0], straight(20.0)) == "too far right, 2.0 m"
    south = straight(20.0) * [-1, 1]  # direction of travel turned round: right and left swap
    assert explain(south + [0, 2.0], south) == "too far left, 2.0 m"


def test_drawing_marks_the_image_and_leaves_the_original_alone():
    image = np.zeros((874, 1164, 3), np.uint8)
    paths = np.stack([straight(20.0), straight(20.0) + [0, 8.0]])
    out = draw_paths(image, paths, np.array([0.8, 0.2]), 0, truth=straight(20.0) + [0, -8.0], pitch_deg=1.8)
    assert not image.any()
    assert (out == GREEN).all(-1).any()
    middle = out[600:700, 560:604].reshape(-1, 3).astype(int)
    assert (abs(middle - np.array(BLUE) * 0.45) <= 2).all(-1).any()
    still = np.zeros((1, 30, 2))
    draw_paths(image, still, np.ones(1), 0, truth=still[0])  # standing still must not crash
