import pytest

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
