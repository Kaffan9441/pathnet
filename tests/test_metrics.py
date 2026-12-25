import numpy as np
import pytest

from pathnet.ego_mlp import fit_and_predict, rotate
from pathnet.evaluation import check_test_unused
from pathnet.metrics import along_and_sideways, by_distance, curvature, path_errors, pick, safest_choice, slices

T = np.arange(1, 31) * 0.1


def straight(speed):
    return np.stack([speed * T, 0 * T], axis=1)[None]


def circle(radius, speed=20.0):
    a = speed * T / radius
    return np.stack([radius * np.sin(a), radius * (1 - np.cos(a))], axis=1)[None]


def test_errors_of_a_known_offset():
    e = path_errors(straight(10.0) + [3.0, 4.0], straight(10.0))
    assert e["ade"][0] == pytest.approx(5) and e["at_1s"][0] == pytest.approx(5)
    assert e["along"][0] == pytest.approx(3) and e["sideways"][0] == pytest.approx(4)


def test_errors_are_read_at_the_right_time():
    e = path_errors(straight(11.0), straight(10.0))  # 1 m/s too fast
    assert [e[f"at_{h}s"][0] for h in (1, 2, 3)] == pytest.approx([1.0, 2.0, 3.0])


def test_wrong_speed_on_a_curve_is_an_error_along_the_road():
    along, sideways = along_and_sideways(circle(200.0, speed=21.0), circle(200.0, speed=20.0))
    assert along[0, -1] == pytest.approx(3.0, abs=0.05) and sideways[0, -1] < 0.1


def test_standing_still_uses_the_camera_axis():
    along, sideways = along_and_sideways(np.full((1, 30, 2), [2.0, 1.0]), np.zeros((1, 30, 2)))
    assert along[0, 0] == 2.0 and sideways[0, 0] == 1.0


@pytest.mark.parametrize("radius", [100.0, 500.0, 2000.0])
def test_curvature_recovers_the_radius(radius):
    assert 1 / curvature(circle(radius))[0] == pytest.approx(radius, rel=0.02)


def test_pick_separates_the_confident_path_from_the_best_one():
    truth = straight(10.0)
    paths = np.stack([truth + [0, 5.0], truth], axis=1)  # the second is perfect
    out = pick(paths, np.array([[0.9, 0.1]]), truth)
    assert path_errors(out["most_confident"], truth)["ade"][0] == pytest.approx(5)
    assert path_errors(out["best_of_k"], truth)["ade"][0] == 0


def test_safest_path_is_the_middle_one_when_the_scores_cannot_decide():
    paths = np.stack([straight(v)[0] for v in (10.0, 20.0, 30.0)])[None]
    assert safest_choice(paths, np.array([[0.35, 0.31, 0.34]])) == [1]
    assert safest_choice(paths, np.array([[0.9, 0.05, 0.05]])) == [0]  # a clear favourite still wins


def test_slices_put_each_example_in_the_right_place():
    truth = np.concatenate([straight(0.0), straight(30.0), circle(300.0)])
    m = slices(truth, np.array([0.0, 30.0, 20.0]), np.array(["a", "a", "b"]), np.array([True, True, False]))
    assert m["all moving"].tolist() == [False, True, True]
    assert m["speed: stopped (<7 km/h)"].tolist() == [True, False, False]
    assert m["curve: sharp (<500 m)"].tolist() == [False, False, True]
    assert m["road: new"].tolist() == [False, False, True]
    assert m["drive: a"].tolist() == [False, True, False]


def test_by_distance_uses_only_points_in_range():
    truth = straight(20.0)  # 2, 4, ... 60 m ahead
    paths = truth.copy()
    paths[0, truth[0, :, 0] >= 30, 1] += 1.0
    out = by_distance(paths, truth)
    assert out["10-20 m"] == {"points": 5, "total": 0.0, "forward": 0.0, "sideways": 0.0}
    assert out["30-50 m"]["sideways"] == 1.0


def test_rotate_turns_right():
    np.testing.assert_allclose(rotate(np.array([[[1.0, 0.0]]]), np.array([90.0])), [[[0.0, 1.0]]], atol=1e-12)


def test_ego_mlp_learns_constant_speed_driving():
    rng = np.random.default_rng(0)
    speed = rng.uniform(5, 30, 3000)
    history = np.stack([np.repeat(speed[:, None], 4, 1), np.zeros((3000, 4))], axis=-1)
    truth = np.stack([speed[:, None] * T, np.zeros((3000, 30))], axis=-1)
    none = np.zeros(3000)
    out = fit_and_predict(history[:2500], truth[:2500], none[:2500], history[2500:], none[2500:], steps=400, batch=256)
    assert np.linalg.norm(out - truth[2500:], axis=-1).mean() < 1.0


def test_the_test_split_can_be_scored_once(tmp_path):
    record = tmp_path / "test_x.json"
    check_test_unused(record)
    record.write_text("{}")
    with pytest.raises(SystemExit, match="already scored"):
        check_test_unused(record)
