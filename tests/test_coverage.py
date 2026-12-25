"""Road coverage and the choice of held-out stretches, on a made-up straight road."""

import numpy as np
import pytest

from pathnet.coverage import Track, band_table, describe, propose, read_track, road_km
from pathnet.splits import split_drives


def road(n_drives=20, length_km=20.0, bends=((4, 6), (13, 15))):
    km, tracks = [], []
    for d in range(n_drives):
        here = np.arange(0.01, length_km, 0.025)  # 25 m/s, one row per second
        bend = np.where(np.any([(here >= a) & (here < b) for a, b in bends], axis=0), 1 / 300, 0.0)
        km.append(here)
        tracks.append(Track(f"car|{d}", np.zeros((len(here), 3)), np.full(len(here), 25.0), bend))
    return km, tracks


def test_proposal_takes_two_separate_curvy_stretches():
    best = propose(band_table(*road()), max_lost=0.35)[0]
    (a, b), (c, d) = sorted([best["val_km"], best["test_km"]])
    assert c - b >= 2.0 - 1e-6  # training keeps road between them
    assert a < 6 and b > 4 and c < 15 and d > 13  # each reaches one of the two bends
    assert best["val_curvy"] > 0.1 and best["test_curvy"] > 0.1
    assert best["training_lost"] <= 0.35


def test_a_stretch_without_bends_is_not_proposed():
    assert propose(band_table(*road(bends=((4, 6),)))) == []  # only one place has curves


def test_describe_agrees_with_the_proposal():
    table = band_table(*road())
    best = propose(table)[0]
    same = describe(table, best["val_km"], best["test_km"])
    for key in ("val_minutes", "test_minutes", "val_curvy", "test_curvy", "training_lost"):
        assert same[key] == pytest.approx(best[key], abs=0.2)


def test_minutes_add_up():
    km, tracks = road(n_drives=3)
    table = band_table(km, tracks)
    assert table["minutes"].sum() * 60 == pytest.approx(sum(len(k) for k in km))
    assert table["drives"].max() == 3


def test_track_reads_speed_and_bend_from_poses(tmp_path):
    seg = tmp_path / "0"
    (seg / "global_pose").mkdir(parents=True)
    angle = np.arange(1200) / 20 * 20.0 / 400  # 20 m/s around a 400 m circle
    with open(seg / "global_pose/frame_positions", "wb") as f:
        np.save(f, np.column_stack([400 * np.cos(angle), 400 * np.sin(angle), np.zeros(1200)]) + 4e6)
    track = read_track("car|a", [seg])
    np.testing.assert_allclose(track.speed, 20.0, rtol=0.01)
    np.testing.assert_allclose(1 / track.bend, 400, rtol=0.01)


def test_road_length_counts_repeated_drives_once():
    one = np.column_stack([np.arange(0, 10_000, 25.0) + 1, np.full(400, 50.0), np.full(400, 50.0)])
    assert road_km(one) == pytest.approx(10.0, rel=0.05)
    assert road_km(np.concatenate([one, one + [0, 4, 0]])) == road_km(one)


def test_more_drives_can_be_held_out():
    drives = {f"a|{i:03d}": (5.0 + i * 0.1, 5) for i in range(90)}
    split = split_drives(drives, held_out=0.2)
    assert [len(split[s]) for s in ("train", "val", "test")] == [54, 18, 18]


def test_adding_data_never_moves_a_held_out_drive():
    first = {f"a|{i:03d}": (5.0 + i, 5) for i in range(18)}
    old = split_drives(first, seed=1)
    more = first | {f"a|new{i:03d}": (5.0 + i * 0.3, 5) for i in range(60)}
    new = split_drives(more, seed=2, held_out=0.2, keep=old)
    for side in ("val", "test"):
        assert set(old[side]) <= set(new[side]) and len(new[side]) > len(old[side])
    assert sorted(sum(new.values(), [])) == sorted(more)
