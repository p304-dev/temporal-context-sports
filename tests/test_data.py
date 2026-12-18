import json
import re

import numpy as np
import pytest

from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2
from SoccerNet.utils import getListGames

from src import data, spotting

GRID_FPS = (2, 1, 0.5, 0.25)


@pytest.mark.parametrize("fps,s", [(2, 1), (1, 2), (0.5, 4), (0.25, 8)])
def test_r2_stride_for_grid_fps(fps, s):
    """R2: stride is 2 / fps for every grid fps."""
    assert data.stride(fps) == s


@pytest.mark.parametrize("fps", [0.3, 3, 0, -1])
def test_e1_fps_not_dividing_native_raises(fps):
    """E1 (R2): fps whose stride 2 / fps is not a positive integer raises ValueError."""
    with pytest.raises(ValueError):
        data.stride(fps)


def test_e5_event_past_end_maps_to_last_frame():
    """E5 (R5): an event after the last feature frame is clipped to the last frame."""
    assert data.label_frame(10**9, s=1, n_frames=100) == 99
    assert data.label_frame(10**9, s=8, n_frames=100) == 99


def test_e7_ties_round_up_not_to_even():
    """E7 (R5): n / s ending in .5 rounds up (Python round() would round 0.5 and 2.5 down)."""
    assert data.label_frame(500, s=2, n_frames=100) == 1   # n = 1, n / s = 0.5
    assert data.label_frame(2500, s=2, n_frames=100) == 3  # n = 5, n / s = 2.5


@pytest.mark.parametrize("fps", GRID_FPS)
def test_e7_label_round_trip_lands_in_evaluator_bin(fps):
    """E7 (R5, R14): label -> subsampled frame -> ms lands within s/2 native frames of the
    evaluator's 2 fps ground-truth bin, and in exactly that bin at 2 fps."""
    s = data.stride(fps)
    for ms in list(range(0, 3_000_000, 137)) + [500, 2500, 4999, 5000, 5001]:
        n = int(2 * (ms / 1000))  # evaluator's label2vector bin
        i = data.label_frame(ms, s, n_frames=10**7)
        back = int(2 * (spotting.position_ms(i, fps) / 1000))  # evaluator's predictions2vector bin
        assert abs(back - n) <= s // 2, (ms, i, back, n)
        if fps == 2:
            assert back == n


GRID_WINDOWS = (4, 8, 16, 32, 64)


# E2: expected k per (window_s, fps), written out by hand.
EXPECTED_K = {
    2: {4: 4, 8: 8, 16: 16, 32: 32, 64: 64},
    1: {4: 2, 8: 4, 16: 8, 32: 16, 64: 32},
    0.5: {4: 1, 8: 2, 16: 4, 32: 8, 64: 16},
    0.25: {4: 0, 8: 1, 16: 2, 32: 4, 64: 8},
}


@pytest.mark.parametrize("window_s", GRID_WINDOWS)
@pytest.mark.parametrize("fps", GRID_FPS)
def test_e2_k_and_w_for_every_grid_cell(window_s, fps):
    """E2 (R3): k matches the hand-written table for all 20 cells, and the window spans
    exactly window_s seconds (2k / fps) except 4 s @ 0.25 fps, which is the center alone."""
    k = data.window_k(window_s, fps)
    assert k == EXPECTED_K[fps][window_s]
    if (window_s, fps) == (4, 0.25):
        assert 2 * k + 1 == 1
    else:
        assert 2 * k / fps == window_s


@pytest.mark.parametrize("window_s", [0, -4])
def test_e2_nonpositive_window_raises(window_s):
    """E2 (R3): window_s <= 0 raises ValueError."""
    with pytest.raises(ValueError):
        data.window_k(window_s, 2)


def test_e3_w1_window_is_center_frame_only():
    """E3 (R3): with k = 0 the window is the center frame alone."""
    x = np.arange(10, dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    w = data.windows(x, np.array([0, 5, 9]), k=0)
    assert w.shape == (3, 1, 3)
    assert w[:, 0, 0].tolist() == [0, 5, 9]


def test_e4_edges_pad_by_repeating_first_and_last_frame():
    """E4 (R4): windows at the first and last frame keep length W, padded by repetition."""
    x = np.arange(10, dtype=np.float32)[:, None]
    w = data.windows(x, np.array([0, 9]), k=3)
    assert w.shape == (2, 7, 1)
    assert w[0, :, 0].tolist() == [0, 0, 0, 0, 1, 2, 3]
    assert w[1, :, 0].tolist() == [6, 7, 8, 9, 9, 9, 9]


def _write_game(root, annotations, n_native=200):
    game = root / "league/season/game"
    game.mkdir(parents=True)
    for h in (1, 2):
        np.save(game / f"{h}_ResNET_TF2_PCA512.npy", np.arange(n_native, dtype=np.float32)[:, None].repeat(512, 1))
    (game / "Labels-v2.json").write_text(json.dumps({"annotations": annotations}))
    return "league/season/game"


def _ann(half, ms, label):
    return {"gameTime": f"{half} - 00:00", "position": str(ms), "label": label}


def test_r2_load_keeps_native_frames_0_s_2s(tmp_path):
    """R2: subsampling keeps native frames 0, s, 2s, ... of each half."""
    game = _write_game(tmp_path, [])
    halves = data.load_game(tmp_path, game, fps=0.25)
    assert [h["x"].shape for h in halves] == [(25, 512), (25, 512)]
    assert halves[0]["x"][:3, 0].tolist() == [0, 8, 16]
    assert halves[0]["x"].dtype == np.float32


def test_e6_two_events_on_one_frame_give_two_hot_target(tmp_path):
    """E6 (R6): two events on the same subsampled frame set both classes; others all zero.
    Labels outside the v2 dictionary are skipped, as the evaluator does."""
    game = _write_game(tmp_path, [_ann(2, 10_000, "Goal"), _ann(2, 10_400, "Corner"), _ann(1, 5_000, "Not a class")])
    halves = data.load_game(tmp_path, game, fps=1)
    y = halves[1]["y"]
    assert y.shape == (100, 17)
    assert set(np.flatnonzero(y[10])) == {EVENT_DICTIONARY_V2["Goal"], EVENT_DICTIONARY_V2["Corner"]}
    assert y.sum() == 2
    assert halves[0]["y"].sum() == 0


@pytest.mark.parametrize("fps,excluded", [(2, 9), (1, 5), (0.5, 3), (0.25, 1)])
def test_e11_negative_exclusion_counts(fps, excluded):
    """E11 (R10): one isolated event excludes |j - i| / fps <= 2 s: 9 frames at 2 fps,
    1 frame at 0.25 fps."""
    allowed = data.negative_mask([50], n_frames=100, fps=fps)
    assert (~allowed).sum() == excluded
    assert not allowed[50]


@pytest.mark.parametrize("fps", [2, 0.25])
def test_e11_sampled_negatives_respect_rule_and_balance(synth_games, fps):
    """E11, R10: an epoch holds every positive frame plus as many negatives; each negative
    is more than 2 s from every event of its half, recomputed from Labels-v2.json; the
    same seed gives the same sample."""
    root, games = synth_games
    game = games["train"]
    halves = data.load_game(root, game, fps=fps)
    a = data.sample_epoch(halves, np.random.default_rng(0))
    b = data.sample_epoch(halves, np.random.default_rng(0))
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    half_idx, frames = a
    is_pos = np.array([halves[h]["y"][f].any() for h, f in zip(half_idx, frames)])
    assert is_pos.sum() == sum(int(h["y"].any(1).sum()) for h in halves) == 34
    assert (~is_pos).sum() == is_pos.sum()
    s = data.stride(fps)
    events = {0: [], 1: []}
    for ann in json.loads((root / game / "Labels-v2.json").read_text())["annotations"]:
        h = int(ann["gameTime"][0]) - 1
        events[h].append(data.label_frame(int(ann["position"]), s, len(halves[h]["x"])))
    for h, f in zip(half_idx[~is_pos], frames[~is_pos]):
        assert all(abs(f - i) / fps > 2 for i in events[h]), (h, f)


def test_r1a_lists_split_games_present(synth_games):
    """R1a: --smoke uses the listed games present on disk."""
    root, games = synth_games
    for split, game in games.items():
        assert data.list_games(root, split, smoke=True) == [game]


@pytest.mark.parametrize("index", [1, 50, 99])
def test_e12_full_run_with_missing_game_raises_naming_it(synth_games, index):
    """E12 (R1a): a full run with listed games missing raises, naming each missing game,
    not only the first few."""
    root, games = synth_games
    missing = getListGames("test")[index]
    assert missing != games["test"]
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        data.list_games(root, "test", smoke=False)


def test_r1a_smoke_with_no_games_present_raises(tmp_path):
    """R1a: --smoke with none of a split's games on disk raises instead of running empty."""
    with pytest.raises(FileNotFoundError):
        data.list_games(tmp_path, "valid", smoke=True)


def test_e4_windows_stop_at_each_half_edge_when_halves_are_stacked():
    """E4 (R4): with several halves stacked in one array, padding repeats the edge frame of
    the center's own half, never a frame from the neighbouring half."""
    x = np.arange(10, dtype=np.float32)[:, None]  # half A = frames 0-4, half B = 5-9
    w = data.windows(x, np.array([4, 5]), k=2, bounds=(np.array([0, 5]), np.array([4, 9])))
    assert w[0, :, 0].tolist() == [2, 3, 4, 4, 4]
    assert w[1, :, 0].tolist() == [5, 5, 5, 6, 7]


def test_r6_not_shown_events_are_positives(tmp_path):
    """R6: "not shown" events are positives. The headline average-mAP counts them as ground
    truth (evaluator: target != 0, recall over visible + unshown)."""
    game = _write_game(tmp_path, [{**_ann(1, 10_000, "Goal"), "visibility": "not shown"}])
    halves = data.load_game(tmp_path, game, fps=2)
    assert halves[0]["y"][20, EVENT_DICTIONARY_V2["Goal"]] == 1
    assert not halves[0]["neg"][20]


@pytest.mark.parametrize("fps", [2, 0.25])
def test_r19a_load_game_memory_maps_features(synth_games, fps):
    """R19a (step 8): feature files are memory-mapped, not read into RAM, so valid and
    test games cost no RAM until windows() pulls their frames."""
    root, games = synth_games
    halves = data.load_game(root, games["valid"], fps=fps)
    assert all(isinstance(h["x"], np.memmap) for h in halves)
    assert all(h["x"].dtype == np.float32 for h in halves)
