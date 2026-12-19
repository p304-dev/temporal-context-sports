import csv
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
