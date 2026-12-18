"""R22: synthetic SoccerNet-v2 games in the real on-disk layout, for smoke runs and tests."""
import json
from pathlib import Path

import numpy as np
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2
from SoccerNet.utils import getListGames

SPLITS = ("train", "valid", "test")
NATIVE_FPS = 2
DIM = 512


def write_games(root, half_minutes=10, seed=0):
    """Write one fake game per split, named after that split's first real game.

    Each half holds every v2 class once, 30 s apart, so every class can be scored.
    An event adds its class pattern to native frames n-4..n+4 with a triangular weight,
    so the nearest kept frame still carries it after subsampling to 0.25 fps.
    Returns {split: game}.
    """
    if half_minutes * 60 < 520:
        raise ValueError("half_minutes must fit 17 events 30 s apart (>= 9 min)")
    rng = np.random.default_rng(seed)
    classes = sorted(EVENT_DICTIONARY_V2, key=EVENT_DICTIONARY_V2.get)
    patterns = rng.standard_normal((len(classes), DIM)).astype(np.float32)
    n_frames = half_minutes * 60 * NATIVE_FPS
    games = {}
    for split in SPLITS:
        game = getListGames(split)[0]
        game_dir = Path(root) / game
        game_dir.mkdir(parents=True, exist_ok=True)
        annotations = []
        for half in (1, 2):
            x = rng.standard_normal((n_frames, DIM)).astype(np.float32)
            for k, c in enumerate(rng.permutation(len(classes))):
                ms = int((20 + 30 * k + rng.uniform(0, 5)) * 1000)
                n = ms * NATIVE_FPS // 1000
                for o in range(-4, 5):
                    x[n + o] += (1 - abs(o) / 5) * patterns[c]
                s = ms // 1000
                annotations.append({
                    "gameTime": f"{half} - {s // 60:02d}:{s % 60:02d}",
                    "label": classes[c],
                    "position": str(ms),
                    "team": "not applicable",
                    "visibility": "visible",
                })
            np.save(game_dir / f"{half}_ResNET_TF2_PCA512.npy", x)
        (game_dir / "Labels-v2.json").write_text(json.dumps({"UrlLocal": game, "annotations": annotations}))
        games[split] = game
    return games
