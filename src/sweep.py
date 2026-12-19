"""R16-R19, R23-R24: run the window x fps x seed grid, one CSV row per finished cell.

python -m src.sweep --data_dir /content/SoccerNet --fps 2 --csv <Drive>/sweep.csv
python -m src.sweep --smoke    # 2 windows x 2 fps x 1 seed on synthetic games, then the plot

Each cell runs `python -m src.train` in a fresh process, so its peak RAM is its own and a
crash leaves nothing behind. Only one sweep may write a given CSV at a time (R18).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from src import synth

WINDOWS = (4, 8, 16, 32, 64)
FPS = (2, 1, 0.5, 0.25)
SEEDS = (0, 1, 2)
COLUMNS = ["window_s", "fps", "seed", "k", "loose_amap", "tight_amap", "best_epoch", "train_seconds"]
SMOKE_GRID = [(w, f, 0) for f in (2, 0.5) for w in (4, 16)]
REPO = Path(__file__).resolve().parent.parent


def grid(fps=None):
    """R16: all 60 cells; R19: or the 15 of one fps. Seed-major, so each seed's curve
    completes early."""
    if fps is not None and fps not in FPS:
        raise ValueError(f"fps {fps} is not in the grid {FPS}")
    return [(w, f, s) for f in FPS if fps in (None, f) for s in SEEDS for w in WINDOWS]


def key(window_s, fps, seed):
    """Cell identity compared numerically, so "2.0" and 2 match (R18)."""
    return float(window_s), float(fps), int(seed)


def finished(csv_path):
    """R18: keys of the rows already in the CSV. A last row cut off mid-write is removed
    first, so the next append starts on a fresh line and that cell runs again."""
    path = Path(csv_path)
    if not path.exists():
        return set()
    text = path.read_bytes()
    if text and not text.endswith(b"\n"):
        # Truncate in place, never rewrite, so a crash here cannot lose finished rows. A
        # complete row that lacks its newline is dropped too: a crash can cut train_seconds
        # short and still leave 8 fields, so rerunning that cell is the safe choice.
        with open(path, "r+b") as f:
            f.truncate(text.rfind(b"\n") + 1)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (None, COLUMNS):
            raise ValueError(f"{path} has columns {reader.fieldnames}, expected {COLUMNS}")
        return {key(r["window_s"], r["fps"], r["seed"]) for r in reader}


def append_row(csv_path, row):
    """R17: append one complete row and force it to disk before the next cell starts."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({c: row[c] for c in COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def run_grid(cells, csv_path, run_cell, log=print):
    """R17, R18: run every cell not yet in the CSV. A failing cell raises, writes no row,
    and stops the sweep; rerunning resumes from the first missing cell."""
    done = finished(csv_path)
    for cell in cells:
        name = "window_s={} fps={:g} seed={}".format(*cell)
        if key(*cell) in done:
            log(f"skip {name}: already in {csv_path}")
            continue
        t0 = time.time()
        row = run_cell(*cell)
        if key(row["window_s"], row["fps"], row["seed"]) != key(*cell):
            raise ValueError(f"run for {name} returned a row for another cell: {row}")
        append_row(csv_path, row)
        done.add(key(*cell))
        log(f"done {name}: loose {row['loose_amap']:.4f} tight {row['tight_amap']:.4f} "
            f"best_epoch {row['best_epoch']} ({(time.time() - t0) / 60:.1f} min)")


def train_cell(data_dir, smoke=False):
    """A run_cell that trains one cell with `python -m src.train` in a fresh process,
    streams its log, and returns its JSON row."""
    def run_cell(window_s, fps, seed):
        cmd = [sys.executable, "-u", "-m", "src.train", "--data_dir", str(data_dir),
               "--window_s", str(window_s), "--fps", str(fps), "--seed", str(seed)]
        lines = []
        with subprocess.Popen(cmd + (["--smoke"] if smoke else []), cwd=REPO,
                              stdout=subprocess.PIPE, text=True) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
                lines.append(line)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
        return json.loads(next(line for line in reversed(lines) if line.startswith("{")))
    return run_cell


def smoke(data_dir, out_dir):
    """R23, R24: run SMOKE_GRID on CPU into out_dir, then plot. Returns (csv, png) paths."""
    from src import plot_sweep  # here, not at the top: plot_sweep imports this module

    out_dir = Path(out_dir)
    csv_path, png = out_dir / "sweep.csv", out_dir / "partA_sweep.png"
    run_grid(SMOKE_GRID, csv_path, train_cell(data_dir, smoke=True))
    plot_sweep.plot(csv_path, png, title="SMOKE TEST: synthetic games, not results")
    return csv_path, png


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", help="SoccerNet root; with --smoke, defaults to 3 synthetic games")
    p.add_argument("--fps", type=float, help="run only this fps subset (R19)")
    p.add_argument("--csv", default="results/sweep.csv", help="results CSV; on Colab, a Drive path")
    p.add_argument("--smoke", action="store_true", help="tiny CPU sweep into a temp dir (R23, R24)")
    a = p.parse_args(argv)
    if not a.smoke and not a.data_dir:
        p.error("--data_dir is required without --smoke")
    t0 = time.time()
    if a.smoke:
        out = tempfile.mkdtemp(prefix="sweep_smoke_")  # kept so the figure can be opened
        if a.data_dir:
            csv_path, png = smoke(a.data_dir, out)
        else:
            with tempfile.TemporaryDirectory() as games:
                synth.write_games(games)
                csv_path, png = smoke(games, out)
        print(Path(csv_path).read_text(), end="")
        print(f"figure {png}")
    else:
        run_grid(grid(a.fps), a.csv, train_cell(a.data_dir))
    print(f"elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
