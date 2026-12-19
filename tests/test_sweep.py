import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from src import sweep

REPO = Path(__file__).resolve().parent.parent
HEADER = ",".join(sweep.COLUMNS) + "\n"


def _row(window_s, fps, seed):
    return {"window_s": window_s, "fps": fps, "seed": seed, "k": 0, "loose_amap": 0.5,
            "tight_amap": 0.25, "best_epoch": 4, "train_seconds": 1.0}


def _read(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _keys(rows):
    return [sweep.key(r["window_s"], r["fps"], r["seed"]) for r in rows]


def _runner(calls, fail_on=None):
    def run_cell(window_s, fps, seed):
        calls.append((window_s, fps, seed))
        if (window_s, fps, seed) == fail_on:
            raise RuntimeError("simulated crash")
        return _row(window_s, fps, seed)
    return run_cell


def quiet(_):
    pass


def test_r16_grid_has_60_unique_cells_and_r19_subsets_by_fps():
    """R16: 5 windows x 4 fps x 3 seeds = 60 cells. R19: one fps subset is 15 cells; an
    fps outside the grid raises."""
    cells = sweep.grid()
    assert len(cells) == len(set(cells)) == 60
    assert {f for _, f, _ in cells} == {2, 1, 0.5, 0.25}
    assert sweep.grid(fps=2.0) == [c for c in cells if c[1] == 2]
    assert len(sweep.grid(fps=0.5)) == 15
    with pytest.raises(ValueError):
        sweep.grid(fps=0.3)


def test_e10_crash_writes_no_row_and_resume_runs_only_missing_cells(tmp_path):
    """E10 (R17, R18): a crashing cell writes no row and stops the sweep; a rerun runs only
    the missing cells, once each; a third run runs nothing."""
    csv_path = tmp_path / "drive" / "sweep.csv"
    cells = [(4, 2, 0), (8, 2, 0), (16, 2, 0)]
    calls = []
    with pytest.raises(RuntimeError):
        sweep.run_grid(cells, csv_path, _runner(calls, fail_on=(8, 2, 0)), log=quiet)
    assert calls == [(4, 2, 0), (8, 2, 0)]
    assert _keys(_read(csv_path)) == [(4.0, 2.0, 0)]

    calls.clear()
    sweep.run_grid(cells, csv_path, _runner(calls), log=quiet)
    assert calls == [(8, 2, 0), (16, 2, 0)]
    assert _keys(_read(csv_path)) == [(4.0, 2.0, 0), (8.0, 2.0, 0), (16.0, 2.0, 0)]

    calls.clear()
    sweep.run_grid(cells, csv_path, _runner(calls), log=quiet)
    assert calls == []


def test_r18_resume_matches_cells_numerically(tmp_path):
    """R18: a row written as 16.0 / 2.0 / 0 counts as cell (16, 2, 0)."""
    csv_path = tmp_path / "sweep.csv"
    csv_path.write_text(HEADER + "16.0,2.0,0,16,0.5,0.3,4,1.0\n")
    calls = []
    sweep.run_grid([(16, 2, 0), (16, 0.5, 0)], csv_path, _runner(calls), log=quiet)
    assert calls == [(16, 0.5, 0)]


def test_r18_partial_last_line_is_dropped_and_its_cell_reruns(tmp_path):
    """R18: a row cut off mid-write (no trailing newline) is removed before appending, so
    the CSV stays well-formed, and its cell runs again."""
    csv_path = tmp_path / "sweep.csv"
    csv_path.write_text(HEADER + "4,2,0,2,0.5,0.3,4,1.0\n8,2,0,4,0.4")
    calls = []
    sweep.run_grid([(4, 2, 0), (8, 2, 0)], csv_path, _runner(calls), log=quiet)
    assert calls == [(8, 2, 0)]
    rows = _read(csv_path)
    assert _keys(rows) == [(4.0, 2.0, 0), (8.0, 2.0, 0)]
    assert all(v not in (None, "") for r in rows for v in r.values())


def test_r17_csv_with_other_columns_raises(tmp_path):
    """R17: resuming from a file that is not a sweep CSV raises instead of appending to it."""
    csv_path = tmp_path / "sweep.csv"
    csv_path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        sweep.run_grid([(4, 2, 0)], csv_path, _runner([]), log=quiet)
    assert csv_path.read_text() == "a,b\n1,2\n"


def test_r17_row_for_another_cell_is_not_written(tmp_path):
    """R17: a run that returns a row for a different cell raises; nothing is written."""
    csv_path = tmp_path / "sweep.csv"
    with pytest.raises(ValueError):
        sweep.run_grid([(4, 2, 0)], csv_path, lambda w, f, s: _row(8, f, s), log=quiet)
    assert not csv_path.exists()


def test_r25_sweep_smoke_end_to_end(sweep_smoke):
    """R23-R25: the sweep smoke runs 2 windows x 2 fps x 1 seed, each through src.train in
    its own process and the official evaluate(), one row per cell, then the plot. R24:
    both outputs sit in a temp dir, never results/ or figures/."""
    csv_path, png = sweep_smoke
    rows = _read(csv_path)
    assert sorted(_keys(rows)) == sorted(sweep.key(*c) for c in sweep.SMOKE_GRID)
    assert len(sweep.SMOKE_GRID) == 4
    assert all(0 <= float(r[m]) <= 1 for r in rows for m in ("loose_amap", "tight_amap"))
    assert png.stat().st_size > 0
    for path in (csv_path, png):
        assert REPO / "results" not in path.resolve().parents
        assert REPO / "figures" not in path.resolve().parents


@pytest.mark.parametrize("smoke", [False, True])
def test_r9_every_cell_runs_train_with_only_its_cell_flags(monkeypatch, smoke):
    """R9: each cell calls src.train with only data_dir, window_s, fps and seed, so every
    full-run cell shares one CONFIG; --smoke is added only in smoke mode."""
    calls = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
            self.stdout = iter(["epoch log\n", json.dumps(_row(16, 2, 0)) + "\n"])
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(sweep.subprocess, "Popen", FakePopen)
    assert sweep.train_cell("D", smoke=smoke)(16, 2, 0) == _row(16, 2, 0)
    assert calls == [[sys.executable, "-u", "-m", "src.train", "--data_dir", "D", "--window_s",
                      "16", "--fps", "2", "--seed", "0"] + (["--smoke"] if smoke else [])]


def test_r24_main_smoke_ignores_csv_and_writes_to_temp_dirs(tmp_path, monkeypatch):
    """R24: `python -m src.sweep --smoke` runs on freshly written synthetic games and puts
    its CSV and figure in a temp dir; the --csv path (default results/sweep.csv) is never
    touched."""
    seen = {}

    def fake_smoke(data_dir, out_dir):
        seen["games"], seen["out"] = Path(data_dir), Path(out_dir)
        assert len(list(Path(data_dir).rglob("Labels-v2.json"))) == 3
        csv_path, png = Path(out_dir) / "sweep.csv", Path(out_dir) / "partA_sweep.png"
        csv_path.write_text(HEADER)
        png.write_bytes(b"png")
        return csv_path, png

    monkeypatch.setattr(sweep, "smoke", fake_smoke)
    target = tmp_path / "results" / "sweep.csv"
    try:
        sweep.main(["--smoke", "--csv", str(target)])
    finally:
        shutil.rmtree(seen.get("out", tmp_path / "none"), ignore_errors=True)
    assert not target.exists()
    temp_root = Path(tempfile.gettempdir()).resolve()
    for path in seen.values():
        assert temp_root in path.resolve().parents
        assert REPO / "results" not in path.resolve().parents
        assert REPO / "figures" not in path.resolve().parents
