import pytest

from src import sweep, synth


@pytest.fixture(scope="session")
def synth_games(tmp_path_factory):
    """R22: 3 synthetic games (one per split) in the real on-disk layout.

    Returns (root, {split: game}).
    """
    root = tmp_path_factory.mktemp("soccernet")
    return root, synth.write_games(root)


@pytest.fixture(scope="session")
def sweep_smoke(synth_games, tmp_path_factory):
    """R23: the sweep smoke path, run once: (csv path, png path) in a temp dir."""
    root, _ = synth_games
    return sweep.smoke(root, tmp_path_factory.mktemp("sweep_smoke"))
