from pathlib import Path

import numpy as np
import pytest

from pathnet.splits import SPLITS, car_of, load_manifest, road_overlap, save_manifest, split_drives

# Two cars, 21 drives each, every drive a bit faster than the last.
DRIVES = {f"{car}|{i:02d}": (3.0 + i, 5) for car in ("a", "b") for i in range(21)}


def test_every_drive_is_on_exactly_one_side():
    split = split_drives(DRIVES)
    assert sorted(sum(split.values(), [])) == sorted(DRIVES)
    assert [len(split[s]) for s in SPLITS] == [30, 6, 6]


def test_holdout_covers_each_car_at_each_speed():
    split = split_drives(DRIVES, seed=5)
    for side in ("val", "test"):
        assert sorted((car_of(d), int(d[2:]) // 7) for d in split[side]) == [
            (c, g) for c in ("a", "b") for g in (0, 1, 2)]


def test_short_and_parked_drives_are_never_held_out():
    drives = DRIVES | {"a|parked": (0.1, 9), "a|short": (20.0, 1)}
    split = split_drives(drives)
    assert {"a|parked", "a|short"} <= set(split["train"])


def test_split_does_not_depend_on_input_order():
    assert split_drives(DRIVES) == split_drives(dict(reversed(DRIVES.items())))


def test_leaky_manifest_is_refused(tmp_path):
    save_manifest(tmp_path / "s.json", {"drives": {"train": ["a", "b"], "val": ["b"], "test": ["c"]}})
    with pytest.raises(ValueError, match="both"):
        load_manifest(tmp_path / "s.json")


def test_committed_split_is_clean():
    manifest = load_manifest(Path(__file__).parents[1] / "splits/chunks1-3.json")
    assert [len(manifest["drives"][s]) for s in SPLITS] == [51, 6, 6]


def test_road_overlap_finds_nearby_points_only():
    road = np.column_stack([np.arange(0, 1000, 5.0), np.zeros(200), np.zeros(200)])
    query = np.array([[502.0, 10.0, 0.0], [502.0, 40.0, 0.0], [-14.9, 0.0, 0.0], [-20.0, 0.0, 0.0]])
    assert road_overlap(query, road, 15.0).tolist() == [True, False, True, False]
