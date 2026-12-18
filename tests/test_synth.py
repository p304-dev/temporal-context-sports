import json

import numpy as np
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2
from SoccerNet.utils import getListGames


def _labels(root, game):
    return json.loads((root / game / "Labels-v2.json").read_text())["annotations"]


def test_r22_layout_matches_real_games(synth_games):
    """R22: one game per split, real game names, 512-d float32 features, every v2 class."""
    root, games = synth_games
    assert set(games) == {"train", "valid", "test"}
    for split, game in games.items():
        assert game in getListGames(split)
        for half in (1, 2):
            x = np.load(root / game / f"{half}_ResNET_TF2_PCA512.npy")
            assert x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 512
        anns = _labels(root, game)
        assert {a["label"] for a in anns} == set(EVENT_DICTIONARY_V2)
        assert {a["gameTime"][0] for a in anns} == {"1", "2"}


def test_r22_event_features_differ_from_background(synth_games):
    """R22: planted event frames stand out from background frames."""
    root, games = synth_games
    game = games["train"]
    x = np.load(root / game / "1_ResNET_TF2_PCA512.npy")
    events = [int(a["position"]) * 2 // 1000 for a in _labels(root, game) if a["gameTime"][0] == "1"]
    near = {n + o for n in events for o in range(-4, 5)}
    background = x[[i for i in range(len(x)) if i not in near]]
    center = background.mean(axis=0)
    bg_dist = np.linalg.norm(background - center, axis=1)
    ev_dist = np.linalg.norm(x[events] - center, axis=1)
    assert ev_dist.min() > np.percentile(bg_dist, 99)
