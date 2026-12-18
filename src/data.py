"""R2-R6, R10, R1a: SoccerNet features and labels, subsampled and windowed."""

NATIVE_FPS = 2


def stride(fps):
    """R2: native frames per subsampled frame. 2 / fps must be a positive integer."""
    s = NATIVE_FPS / fps if fps > 0 else 0
    if s < 1 or s != int(s):
        raise ValueError(f"fps {fps} must be 2 divided by a positive integer")
    return int(s)


def label_frame(position_ms, s, n_frames):
    """R5: evaluator's native 2 fps bin, then the nearest kept frame (ties up), clipped."""
    n = int(NATIVE_FPS * (position_ms / 1000))  # same expression as SoccerNet's label2vector
    return min(max((2 * n + s) // (2 * s), 0), n_frames - 1)  # floor(n / s + 0.5)
