import pytest

from src import synth


@pytest.fixture(scope="session")
def synth_games(tmp_path_factory):
    """R22: 3 synthetic games (one per split) in the real on-disk layout.

    Returns (root, {split: game}).
    """
    root = tmp_path_factory.mktemp("soccernet")
    return root, synth.write_games(root)
