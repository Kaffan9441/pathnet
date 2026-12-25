import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("run_all", Path(__file__).parents[1] / "scripts/run_all.py")
run_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_all)


@pytest.fixture
def run(tmp_path):
    for name in ("stages", "logs"):
        (tmp_path / name).mkdir()
    (tmp_path / "best.pt").write_text("weights 1")
    return tmp_path


def appends(path, fail_first=False):
    """A command that leaves one line per run, and can fail the first time."""
    code = f"p=open({str(path)!r},'a+'); p.write('x\\n'); p.flush(); p.seek(0); n=len(p.readlines());"
    return [[sys.executable, "-c", code + ("raise SystemExit(n == 1)" if fail_first else "pass")]]


def count(path):
    return len(path.read_text().splitlines())


def test_finished_stages_are_skipped_until_the_model_changes(run):
    out = run / "out"
    assert run_all.run_stage("evaluate", appends(out), run)
    assert run_all.run_stage("evaluate", appends(out), run)
    assert count(out) == 1
    (run / "best.pt").write_text("weights 2")
    assert run_all.run_stage("evaluate", appends(out), run)
    assert count(out) == 2


def test_training_is_not_repeated_because_it_changed_its_own_output(run):
    assert run_all.run_stage("train", appends(run / "out"), run)
    (run / "best.pt").write_text("weights 2")
    assert run_all.run_stage("train", appends(run / "out"), run)
    assert count(run / "out") == 1


def test_a_crashed_stage_is_tried_again_and_a_failed_one_is_not_marked_done(run):
    assert run_all.run_stage("train", appends(run / "out", fail_first=True), run, attempts=2)
    assert count(run / "out") == 2
    assert not run_all.run_stage("demo", [[sys.executable, "-c", "raise SystemExit(1)"]], run)
    assert not (run / "stages/demo.json").exists()


def test_waits_while_the_gpu_is_busy(monkeypatch):
    readings, naps = iter([7000, 6000, 300]), []
    monkeypatch.setattr(run_all, "gpu_memory_used", lambda: next(readings))
    monkeypatch.setattr(run_all.time, "sleep", naps.append)
    run_all.wait_for_gpu(1.0)
    assert len(naps) == 2


def test_timing_waits_for_several_quiet_readings_in_a_row(monkeypatch):
    # training, the end of training, a short dip, busy again, then just the Windows desktop
    readings, naps = iter([(6500, 99), (300, 2), (900, 60), (310, 5), (300, 0), (320, 3)]), []
    monkeypatch.setattr(run_all, "gpu_load", lambda: next(readings))
    monkeypatch.setattr(run_all.time, "sleep", naps.append)
    assert run_all.wait_for_quiet_gpu(1.0) and next(readings, None) is None
    monkeypatch.setattr(run_all, "gpu_load", lambda: (6500, 99))
    assert not run_all.wait_for_quiet_gpu(-1.0)
