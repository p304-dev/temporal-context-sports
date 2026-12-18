"""R9-R12, R15, R23: train one sweep cell, pick the checkpoint on valid, score on test.

python -m src.train --smoke                      # 3 synthetic games, CPU, < 60 s
python -m src.train --smoke --data_dir DIR       # the listed games present in DIR
python -m src.train --data_dir DIR --window_s 16 --fps 2 --seed 0   # full run
"""
import argparse
import copy
import json
import random
import tempfile
import time

import numpy as np
import torch

from src import data, spotting, synth
from src.model import SpotNet

# R9: one shared config for every cell. Smoke only shortens the schedule.
CONFIG = {"hidden": 128, "kernel": 3, "lr": 1e-3, "batch_size": 256, "epochs": 20, "eval_every": 2}
SMOKE = {"batch_size": 32, "epochs": 30, "eval_every": 15}
INFER_BATCH = 512


def seed_everything(seed):
    """R11: seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_half(net, x, k, device):
    """R13: sigmoid scores (n, 17) for every subsampled frame of one half."""
    net.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), INFER_BATCH):
            centers = np.arange(start, min(start + INFER_BATCH, len(x)))
            w = torch.from_numpy(data.windows(x, centers, k)).to(device)
            out.append(torch.sigmoid(net(w)).cpu().numpy())
    return np.concatenate(out)


def evaluate_games(net, games, k, fps, device, data_dir, metrics):
    """R13-R15: spot every half of every game, then score with the official evaluate()."""
    spots = {}
    for game, halves in games.items():
        spots[game] = [(h + 1, f, c, conf)
                       for h, half in enumerate(halves)
                       for f, c, conf in spotting.nms(predict_half(net, half["x"], k, device), fps)]
    return spotting.score(data_dir, spots, fps, metrics)


def run(data_dir, window_s, fps, seed, smoke=False, device=None, log=print):
    """Train one (window_s, fps, seed) cell. Returns the R17 row as a dict."""
    t0 = time.time()
    cfg = {**CONFIG, **(SMOKE if smoke else {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    k = data.window_k(window_s, fps)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    split_games = {s: data.list_games(data_dir, s, smoke) for s in ("train", "valid", "test")}
    load = lambda s: {g: data.load_game(data_dir, g, fps) for g in split_games[s]}
    train_halves = [h for halves in load("train").values() for h in halves]
    valid, test = load("valid"), load("test")

    # Stack train halves once; each sample's window stays inside its own half (R4).
    lengths = np.array([len(h["x"]) for h in train_halves])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    X = np.concatenate([h["x"] for h in train_halves])
    Y = np.concatenate([h["y"] for h in train_halves])
    sample_halves = [{"y": h["y"], "neg": h["neg"]} for h in train_halves]
    del train_halves

    net = SpotNet(hidden=cfg["hidden"], kernel=cfg["kernel"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_loose, best_state, best_epoch = -1.0, None, 0

    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        half_idx, frames = data.sample_epoch(sample_halves, rng)  # R10
        order = rng.permutation(len(frames))
        for b in range(0, len(order), cfg["batch_size"]):
            i = order[b:b + cfg["batch_size"]]
            h, rows = half_idx[i], starts[half_idx[i]] + frames[i]
            w = data.windows(X, rows, k, bounds=(starts[h], starts[h] + lengths[h] - 1))
            loss = loss_fn(net(torch.from_numpy(w).to(device)), torch.from_numpy(Y[rows]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            loose = evaluate_games(net, valid, k, fps, device, data_dir, ("loose",))["loose"]  # R12
            log(f"epoch {epoch} loss {loss.item():.4f} valid loose {loose:.4f} ({time.time() - t0:.0f} s)")
            if loose > best_loose:
                best_loose, best_state, best_epoch = loose, copy.deepcopy(net.state_dict()), epoch

    net.load_state_dict(best_state)
    result = evaluate_games(net, test, k, fps, device, data_dir, ("loose", "tight"))  # R12, R15
    return {"window_s": window_s, "fps": fps, "seed": seed, "k": k,
            "loose_amap": result["loose"], "tight_amap": result["tight"],
            "best_epoch": best_epoch, "train_seconds": round(time.time() - t0, 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", help="SoccerNet root; with --smoke, defaults to 3 synthetic games")
    p.add_argument("--window_s", type=float, default=16)
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="short CPU run (R23)")
    p.add_argument("--device", help="cpu or cuda (default: cuda if available; cpu with --smoke)")
    a = p.parse_args(argv)
    if not a.smoke and not a.data_dir:
        p.error("--data_dir is required without --smoke")
    t0 = time.time()
    device = a.device or ("cpu" if a.smoke else None)
    window_s = int(a.window_s) if a.window_s == int(a.window_s) else a.window_s
    fps = int(a.fps) if a.fps == int(a.fps) else a.fps
    if a.smoke and not a.data_dir:
        with tempfile.TemporaryDirectory() as tmp:
            synth.write_games(tmp)
            row = run(tmp, window_s, fps, a.seed, smoke=True, device=device)
    else:
        row = run(a.data_dir, window_s, fps, a.seed, smoke=a.smoke, device=device)
    print(json.dumps(row))
    print(f"elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
