"""R13-R15: write SoccerNet prediction files and score them with the official evaluate()."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from SoccerNet.Evaluation.ActionSpotting import evaluate
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

CLASSES = sorted(EVENT_DICTIONARY_V2, key=EVENT_DICTIONARY_V2.get)
LABEL_FILE = "Labels-v2.json"
PRED_FILE = "results_spotting.json"
NMS_WINDOW_S = 30  # NetVLAD++ value (R13)


def nms(scores, fps, window_s=NMS_WINDOW_S):
    """R13: per class, keep the top score, suppress frames less than window_s / 2 seconds
    from it, repeat until every frame is covered. scores: (n, C); returns (frame, c, conf)."""
    radius = math.ceil(window_s * fps / 2) - 1  # largest integer |j - i| with |j - i| / fps < window_s / 2
    spots = []
    for c in range(scores.shape[1]):
        s = scores[:, c].astype(np.float64)
        while True:
            i = int(np.argmax(s))
            if np.isneginf(s[i]):
                break
            spots.append((i, c, float(scores[i, c])))
            s[max(i - radius, 0):i + radius + 1] = -np.inf
    return spots


def position_ms(i, fps):
    """R14: time of subsampled frame i in ms."""
    return round(i / fps * 1000)


def write_predictions(pred_root, game, spots, fps):
    """R14: write one game's spots, each (half, frame, class_index, confidence)."""
    preds = []
    for half, frame, c, conf in spots:
        ms = position_ms(frame, fps)
        sec = ms // 1000
        preds.append({
            "gameTime": f"{half} - {sec // 60:02d}:{sec % 60:02d}",
            "label": CLASSES[c],
            "position": str(ms),
            "half": str(half),
            "confidence": float(conf),
        })
    out = Path(pred_root) / game
    out.mkdir(parents=True, exist_ok=True)
    (out / PRED_FILE).write_text(json.dumps({"UrlLocal": game, "predictions": preds}))


def score(data_dir, spots_by_game, fps, metrics=("loose", "tight")):
    """Score {game: spots} with evaluate(); returns {metric: average-mAP}.

    evaluate(dataset=None) treats every folder holding a .json file as a game, so the
    chosen games' labels are staged alone in a temp root, with predictions kept apart.
    """
    with tempfile.TemporaryDirectory() as tmp:
        labels_root, pred_root = Path(tmp) / "labels", Path(tmp) / "preds"
        for game, spots in spots_by_game.items():
            (labels_root / game).mkdir(parents=True)
            shutil.copy(Path(data_dir) / game / LABEL_FILE, labels_root / game / LABEL_FILE)
            write_predictions(pred_root, game, spots, fps)
        return {
            m: float(evaluate(
                SoccerNet_path=str(labels_root), Predictions_path=str(pred_root),
                prediction_file=PRED_FILE, label_files=LABEL_FILE, dataset=None,
                EVENT_DICTIONARY=EVENT_DICTIONARY_V2, version=2, framerate=2, metric=m,
            )["a_mAP"])
            for m in metrics
        }
