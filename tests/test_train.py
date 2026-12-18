from src import train

RESULT_KEYS = {"window_s", "fps", "seed", "k", "loose_amap", "tight_amap", "best_epoch", "train_seconds"}


def test_e9_smoke_cell_is_deterministic_fast_and_learns(synth_games):
    """E9 (R11), R12, R15, R23: two CPU smoke runs of one cell (16 s, 2 fps, seed 0) give
    identical metrics; a run takes under 60 s and learns the synthetic events (loose > 0.5).
    Result keys match the R17 CSV columns."""
    root, _ = synth_games
    a = train.run(root, window_s=16, fps=2, seed=0, smoke=True, device="cpu")
    b = train.run(root, window_s=16, fps=2, seed=0, smoke=True, device="cpu")
    assert set(a) == RESULT_KEYS
    assert (a["window_s"], a["fps"], a["seed"], a["k"]) == (16, 2, 0, 16)
    assert a["train_seconds"] < 60
    assert a["loose_amap"] > 0.5
    assert 0 <= a["tight_amap"] <= 1
    del a["train_seconds"], b["train_seconds"]
    assert a == b
