import json

import numpy as np
import pytest
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

from src import data, spotting

GRID_FPS = (2, 1, 0.5, 0.25)


def _truth_spots(root, game, fps):
    """Ground truth as predictions with confidence 1, via R5 (label -> frame)."""
    s = data.stride(fps)
    n_frames = {h: -(-np.load(root / game / f"{h}_ResNET_TF2_PCA512.npy", mmap_mode="r").shape[0] // s)
                for h in (1, 2)}
    anns = json.loads((root / game / "Labels-v2.json").read_text())["annotations"]
    return [(int(a["gameTime"][0]),
             data.label_frame(int(a["position"]), s, n_frames[int(a["gameTime"][0])]),
             EVENT_DICTIONARY_V2[a["label"]], 1.0) for a in anns]


@pytest.mark.parametrize("fps", GRID_FPS)
def test_round_trip_truth_scores_one(synth_games, fps):
    """R5, R14, builder note on evaluate(dataset=None): ground truth written back as
    predictions scores loose = 1.0 at every grid fps and tight = 1.0 at 2 fps, over two
    staged games."""
    root, games = synth_games
    chosen = [games["valid"], games["test"]]
    metrics = ("loose", "tight") if fps == 2 else ("loose",)
    result = spotting.score(root, {g: _truth_spots(root, g, fps) for g in chosen}, fps, metrics)
    assert set(result) == set(metrics)
    for value in result.values():
        assert value == pytest.approx(1.0)


def test_r14_prediction_file_format(tmp_path):
    """R14: position in ms from frame and fps, half and gameTime match, label by name."""
    spotting.write_predictions(tmp_path, "a/b/c", [(2, 75, EVENT_DICTIONARY_V2["Goal"], 0.9)], fps=0.25)
    pred = json.loads((tmp_path / "a/b/c/results_spotting.json").read_text())["predictions"][0]
    assert pred["position"] == "300000"
    assert pred["half"] == "2"
    assert pred["gameTime"] == "2 - 05:00"
    assert pred["label"] == "Goal"
    assert pred["confidence"] == pytest.approx(0.9)


def test_missing_predictions_score_zero(synth_games):
    """Sanity: a game with no predictions scores 0, so the round trip is not trivially 1."""
    root, games = synth_games
    assert spotting.score(root, {games["test"]: []}, 2, ("loose",))["loose"] == 0.0


def _peaks(n, fps, peaks):
    scores = np.zeros((n, 17), dtype=np.float32)
    for sec, c, conf in peaks:
        scores[int(sec * fps), c] = conf
    return scores


@pytest.mark.parametrize("fps", GRID_FPS)
def test_r13_nms_window_is_fixed_in_seconds(fps):
    """R13: per class, a peak suppresses the other class scores within 30 s / 2 of it, at
    every fps; peaks farther apart and other classes are kept."""
    scores = _peaks(int(600 * fps), fps, [(100, 3, 0.9), (108, 3, 0.8), (140, 3, 0.7), (104, 5, 0.6)])
    spots = spotting.nms(scores, fps)
    kept = {(f, c): conf for f, c, conf in spots if conf > 0}
    assert kept == pytest.approx({(int(100 * fps), 3): 0.9, (int(140 * fps), 3): 0.7, (int(104 * fps), 5): 0.6})


def test_r13_nms_keeps_one_spot_per_suppressed_region():
    """R13: suppression runs until every frame of a class is covered; spots stay >= 15 s apart."""
    rng = np.random.default_rng(0)
    scores = rng.random((1200, 17)).astype(np.float32)
    spots = spotting.nms(scores, fps=2)
    for c in range(17):
        frames = sorted(f for f, cc, _ in spots if cc == c)
        assert np.diff(frames).min() >= 30
        assert frames[0] < 30 and frames[-1] >= 1200 - 30
