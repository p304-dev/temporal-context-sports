import csv
import re
import tracemalloc

from src import train

RESULT_KEYS = {"window_s", "fps", "seed", "k", "loose_amap", "tight_amap", "best_epoch", "train_seconds"}


def test_e9_smoke_cell_is_deterministic_fast_and_learns(synth_games, sweep_smoke):
    """E9 (R11), R12, R15, R23: a CPU smoke run of one cell (16 s, 2 fps, seed 0) gives the
    same metrics as the sweep smoke's run of that cell in a separate process; it takes
    under 60 s and learns the synthetic events (loose > 0.5). Result keys match the R17
    CSV columns. Step 8: the log shows load time, seconds per valid and test evaluate()
    call, and peak RAM."""
    root, _ = synth_games
    lines = []
    a = train.run(root, window_s=16, fps=2, seed=0, smoke=True, device="cpu", log=lines.append)
    with open(sweep_smoke[0], newline="") as f:
        b = next(r for r in csv.DictReader(f) if (r["window_s"], r["fps"], r["seed"]) == ("16", "2", "0"))
    assert set(a) == RESULT_KEYS
    assert (a["window_s"], a["fps"], a["seed"], a["k"]) == (16, 2, 0, 16)
    assert a["train_seconds"] < 60
    assert a["loose_amap"] > 0.5
    assert 0 <= a["tight_amap"] <= 1
    del a["train_seconds"], b["train_seconds"]
    assert a == {c: type(a[c])(v) for c, v in b.items()}
    log = "\n".join(lines)
    assert re.search(r"^loaded 1 train, 1 valid, 1 test games in \d+\.\d s", log, re.M)
    assert re.search(r"^epoch 15 .*\(valid eval \d+\.\d s", log, re.M)
    assert re.search(r"^test eval \d+\.\d s", log, re.M)
    assert re.search(r"^peak RAM (\d+\.\d\d GB|n/a)", log, re.M)


def test_r19a_train_features_held_in_ram_once(synth_games):
    """R19a (step 8): stacking the train games keeps one in-RAM copy of their features,
    not two (the per-game arrays are memory-mapped, so concatenate makes the only copy)."""
    root, games = synth_games
    tracemalloc.start()
    try:
        X, Y, starts, lengths, sample_halves = train.load_train(root, [games["train"]], fps=2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert X.shape == (2400, 512) and lengths.tolist() == [1200, 1200] and starts.tolist() == [0, 1200]
    assert peak < 1.5 * X.nbytes
