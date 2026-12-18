"""R1a, R2-R6, R10: SoccerNet features and labels, subsampled and windowed."""
import json
from pathlib import Path

import numpy as np
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2
from SoccerNet.utils import getListGames

NATIVE_FPS = 2
NUM_CLASSES = len(EVENT_DICTIONARY_V2)
FEATURE_FILE = "{half}_ResNET_TF2_PCA512.npy"
LABEL_FILE = "Labels-v2.json"
NEG_EXCLUSION_S = 2


def stride(fps):
    """R2: native frames per subsampled frame. 2 / fps must be a positive integer."""
    s = NATIVE_FPS / fps if fps > 0 else 0
    if s < 1 or s != int(s):
        raise ValueError(f"fps {fps} must be 2 divided by a positive integer")
    return int(s)


def window_k(window_s, fps):
    """R3: frames on each side of the center; the window holds W = 2k + 1 frames."""
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    stride(fps)
    return int(window_s * fps // 2)


def label_frame(position_ms, s, n_frames):
    """R5: evaluator's native 2 fps bin, then the nearest kept frame (ties up), clipped."""
    n = int(NATIVE_FPS * (position_ms / 1000))  # same expression as SoccerNet's label2vector
    return min(max((2 * n + s) // (2 * s), 0), n_frames - 1)  # floor(n / s + 0.5)


def windows(x, centers, k, bounds=None):
    """R3, R4: (len(centers), 2k + 1, D) windows; edges repeat the first or last frame.

    bounds: optional (first, last) row arrays, one pair per center, for halves stacked in x.
    """
    lo, hi = (0, len(x) - 1) if bounds is None else (bounds[0][:, None], bounds[1][:, None])
    idx = np.clip(np.asarray(centers)[:, None] + np.arange(-k, k + 1), lo, hi)
    return x[idx]


def negative_mask(event_frames, n_frames, fps):
    """R10: True where a frame may be drawn as a negative (> 2 s from every event)."""
    radius = int(NEG_EXCLUSION_S * fps)  # |j - i| / fps <= 2 s, with |j - i| an integer
    allowed = np.ones(n_frames, dtype=bool)
    for i in event_frames:
        allowed[max(i - radius, 0):i + radius + 1] = False
    return allowed


def load_game(data_dir, game, fps):
    """R2, R5, R6, R10: both halves as dicts of x (n, 512), y (n, 17), neg (n,)."""
    s = stride(fps)
    game_dir = Path(data_dir) / game
    # Memory-mapped (R19a): RAM is used only when frames are copied out.
    xs = [np.load(game_dir / FEATURE_FILE.format(half=h), mmap_mode="r")[::s] for h in (1, 2)]
    events = ([], [])
    for a in json.loads((game_dir / LABEL_FILE).read_text())["annotations"]:
        if a["label"] not in EVENT_DICTIONARY_V2:  # the evaluator skips these too
            continue
        h = int(a["gameTime"][0]) - 1
        events[h].append((label_frame(int(a["position"]), s, len(xs[h])), EVENT_DICTIONARY_V2[a["label"]]))
    halves = []
    for x, ev in zip(xs, events):
        y = np.zeros((len(x), NUM_CLASSES), dtype=np.float32)
        for frame, c in ev:
            y[frame, c] = 1
        halves.append({"x": x.astype(np.float32, copy=False), "y": y,
                       "neg": negative_mask([f for f, _ in ev], len(x), fps)})
    return halves


def sample_epoch(halves, rng):
    """R10: every positive frame plus as many allowed negatives; returns (half_idx, frames)."""
    pos = [(h, f) for h, half in enumerate(halves) for f in np.flatnonzero(half["y"].any(1))]
    pool = [(h, f) for h, half in enumerate(halves) for f in np.flatnonzero(half["neg"])]
    picks = rng.choice(len(pool), size=min(len(pos), len(pool)), replace=False)
    chosen = np.array(pos + [pool[i] for i in picks], dtype=np.int64).reshape(-1, 2)
    return chosen[:, 0], chosen[:, 1]


def list_games(data_dir, split, smoke=False):
    """R1a: the official split's games. A full run needs all of them on disk; --smoke
    takes those present (at least one)."""
    def complete(game):
        d = Path(data_dir) / game
        return all((d / f).exists() for f in (FEATURE_FILE.format(half=1), FEATURE_FILE.format(half=2), LABEL_FILE))

    games = getListGames(split)
    present = [g for g in games if complete(g)]
    if not smoke and len(present) < len(games):
        missing = [g for g in games if g not in present]
        raise FileNotFoundError(f"{len(missing)} {split} games incomplete under {data_dir}:\n"
                                + "\n".join(missing))
    if not present:
        raise FileNotFoundError(f"no {split} games found under {data_dir}")
    return present
