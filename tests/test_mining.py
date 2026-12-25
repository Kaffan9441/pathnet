import numpy as np

from pathnet.draw import BLUE, GREEN, draw_paths
from pathnet.mining import explain, find_failures, moments, time_of_day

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


def fake_results(offsets, known, minutes=None):
    """One 20 m/s example per offset (metres to the right), each in its own minute of one drive."""
    n = len(offsets)
    truth = np.tile(straight(20.0), (n, 1, 1))
    paths = truth[:, None] + np.stack([np.zeros(n), offsets], axis=1)[:, None, None]
    return {"paths": paths, "scores": np.ones((n, 1)), "truth": truth, "speed": np.full(n, 20.0),
            "segment": np.arange(n), "frame": np.full(n, 100), "on_known_road": np.array(known),
            "segments": np.array([f"x/d/{m}" for m in (minutes or range(n))])}


def test_failures_next_to_a_segment_boundary_are_still_one():
    # Second 59 of minute 3 and second 1 of minute 4 are two seconds apart.
    raw = fake_results([5.0, 5.0], [True, True], minutes=[3, 4]) | {"frame": np.array([1180, 20])}
    assert len(find_failures(raw, "most_confident", ["overall"], 5)) == 1


def test_known_and_new_road_are_listed_apart_and_nothing_twice():
    raw = fake_results([9.0, 8.0, 3.0, 2.0], [True, True, False, False])
    found = find_failures(raw, "most_confident", ["overall", "known-road", "new-road", "sharp-curve"], 1)
    assert [(f["group"], f["example"]) for f in found] == [("overall", 0), ("known-road", 1), ("new-road", 2)]
    assert [f["road"] for f in found] == ["seen in training", "seen in training", "new"]
    assert found[0]["sideways_m"] == 9.0


def test_explanations():
    assert explain(straight(25.0), straight(20.0)) == "too far ahead (expected more speed), 15.0 m"
    assert explain(straight(20.0) + [0, 2.0], straight(20.0)) == "too far right, 2.0 m"
    fast_and_right = straight(25.0) + [0, 2.0]
    assert explain(fast_and_right, straight(20.0), sideways=True) == "too far right, 2.0 m"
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


def test_time_of_day_comes_from_the_drive_name():
    assert time_of_day("2018-06-02--21-21-45", minute=16, frame=600) == "21:38"
    assert time_of_day("99c94dc769b5d96e|2018-06-02--23-50-00", minute=12, frame=0) == "00:02"
