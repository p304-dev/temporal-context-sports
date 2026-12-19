"""R20, R21: plot the sweep CSV as a two-panel figure. Reads only the CSV.

python -m src.plot_sweep                      # results/sweep.csv -> figures/partA_sweep.png
python -m src.plot_sweep --csv X --out Y      # e.g. the CSV on Drive while the sweep runs
python -m src.plot_sweep --smoke              # made-up numbers into a temp dir (R24)
"""
import argparse
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.sweep import COLUMNS, WINDOWS, grid  # noqa: E402

PANELS = (("loose_amap", "Loose average-mAP (5-60 s tolerance)"),
          ("tight_amap", "Tight average-mAP (1-5 s tolerance)"))
# Ordinal one-hue ramp (validated): darker means more frames per second.
FPS_COLORS = {2: "#0e3d7e", 1: "#1b64be", 0.5: "#338ced", 0.25: "#84b9f3"}
INK, INK_2, GRID_INK, AXIS_INK = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read(csv_path):
    """{metric: {fps: {window_s: [one value per seed]}}}."""
    data = {m: defaultdict(lambda: defaultdict(list)) for m, _ in PANELS}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            for m, _ in PANELS:
                data[m][float(r["fps"])][float(r["window_s"])].append(float(r[m]))
    return data


def plot(csv_path, out_path, title=None):
    """R21: loose (left) and tight (right). One line per fps at the seed mean, a shaded
    band from the seed min to max, log2 x axis. Returns the figure."""
    data = read(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (metric, label) in zip(axes, PANELS):
        for fps in sorted(data[metric], reverse=True):
            windows = sorted(data[metric][fps])
            seeds = [data[metric][fps][w] for w in windows]
            mean = [np.mean(v) for v in seeds]
            color = FPS_COLORS[fps]
            ax.fill_between(windows, [min(v) for v in seeds], [max(v) for v in seeds],
                            color=color, alpha=0.18, linewidth=0)
            ax.plot(windows, mean, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1, label=f"{fps:g} fps")
        ax.set_xscale("log", base=2)
        ax.set_xticks(WINDOWS, [str(w) for w in WINDOWS])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Context window (s)", color=INK_2)
        ax.set_title(label, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID_INK, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS_INK)
        ax.tick_params(colors=INK_2)
    axes[0].set_ylabel("average-mAP (test)", color=INK_2)
    axes[0].legend(title="Frame rate", frameon=False, labelcolor=INK_2)
    if title:
        fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def fake_csv(path):
    """Smoke-only CSV: made-up numbers over the full grid, so the layout can be checked."""
    rng = np.random.default_rng(0)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for window_s, fps, seed in grid():
            loose = 0.3 + 0.04 * np.log2(window_s) + 0.03 * np.log2(fps) + rng.normal(0, 0.01)
            w.writerow([window_s, fps, seed, 0, loose, loose * fps / 3, 4, 0.0])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/sweep.csv")
    p.add_argument("--out", default="figures/partA_sweep.png")
    p.add_argument("--smoke", action="store_true", help="made-up numbers into a temp dir (R23, R24)")
    a = p.parse_args(argv)
    if a.smoke:
        tmp = Path(tempfile.mkdtemp(prefix="plot_smoke_"))  # kept so the figure can be opened
        csv_path, out = tmp / "sweep.csv", tmp / "partA_sweep.png"
        fake_csv(csv_path)
        plot(csv_path, out, title="SMOKE TEST: made-up numbers, not results")
    else:
        csv_path, out = Path(a.csv), Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        plot(csv_path, out)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
