import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src import plot_sweep, sweep

REPO = Path(__file__).resolve().parent.parent
SEED_OFFSET = {0: 0.0, 1: 0.01, 2: 0.05}  # uneven: mean 0.02, median 0.01


def _write(path, seeds):
    """Rows with loose = 0.1 * log2(window) + fps / 10 + SEED_OFFSET[seed]; tight = loose / 2."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(sweep.COLUMNS)
        for window_s, fps, seed in sweep.grid():
            if seed in seeds:
                loose = 0.1 * np.log2(window_s) + fps / 10 + SEED_OFFSET[seed]
                w.writerow([window_s, fps, seed, 0, loose, loose / 2, 4, 1.0])


def test_r21_two_panels_seed_mean_lines_and_min_max_bands(tmp_path):
    """R20, R21: loose left, tight right; one line per fps (seed mean) with a min-max band;
    log2 x axis with ticks 4-64; legend names fps; the PNG is written from the CSV alone."""
    csv_path, out = tmp_path / "sweep.csv", tmp_path / "fig.png"
    _write(csv_path, seeds=(0, 1, 2))
    fig = plot_sweep.plot(csv_path, out)
    assert out.stat().st_size > 0
    loose_ax, tight_ax = fig.axes
    assert "Loose" in loose_ax.get_title(loc="left") and "Tight" in tight_ax.get_title(loc="left")
    for ax, scale in ((loose_ax, 1), (tight_ax, 0.5)):
        lines = ax.get_lines()
        assert [l.get_label() for l in lines] == ["2 fps", "1 fps", "0.5 fps", "0.25 fps"]
        assert len(ax.collections) == 4
        assert ax.get_xscale() == "log"
        assert list(ax.get_xticks()) == [4, 8, 16, 32, 64]
        np.testing.assert_allclose(lines[0].get_xdata(), [4, 8, 16, 32, 64])
        base = [scale * (0.1 * np.log2(w) + 0.2) for w in (4, 8, 16, 32, 64)]
        np.testing.assert_allclose(lines[0].get_ydata(), [b + scale * 0.02 for b in base])  # seed mean
        verts = ax.collections[0].get_paths()[0].vertices  # 2 fps band
        for w, b in zip((4, 8, 16, 32, 64), base):
            ys = verts[np.isclose(verts[:, 0], w), 1]
            assert np.isclose(ys.min(), b) and np.isclose(ys.max(), b + scale * 0.05)  # seed min, max
    assert [t.get_text() for t in loose_ax.get_legend().get_texts()] == ["2 fps", "1 fps", "0.5 fps", "0.25 fps"]
    plt.close(fig)


def test_r21_single_seed_draws_zero_width_band(tmp_path):
    """R21: with one seed the band has zero width and the plot still renders."""
    csv_path, out = tmp_path / "sweep.csv", tmp_path / "fig.png"
    _write(csv_path, seeds=(0,))
    plt.close(plot_sweep.plot(csv_path, out))
    assert out.stat().st_size > 0


def test_r23_r24_plot_smoke_writes_outside_figures():
    """R23, R24: --smoke plots made-up numbers into a temp dir, never figures/."""
    out = plot_sweep.main(["--smoke"])
    assert out.stat().st_size > 0
    assert REPO / "figures" not in out.resolve().parents
    plt.close("all")
