"""R7, R8: small temporal spotting model, same weights for any window length."""
import torch
from torch import nn

from src.data import NUM_CLASSES


def split_pool(h):
    """R7: max over offsets <= 0 and, separately, >= 0 of (B, C, W); W = 2k + 1."""
    k = h.shape[-1] // 2
    return h[..., :k + 1].amax(-1), h[..., k:].amax(-1)


class SpotNet(nn.Module):
    """Two temporal convs, split max-pool around the center frame, linear to 17 logits."""

    def __init__(self, in_dim=512, hidden=128, kernel=3):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel, padding=kernel // 2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2), nn.ReLU(),
        )
        self.head = nn.Linear(2 * hidden, NUM_CLASSES)

    def forward(self, x):
        """x: (B, W, in_dim) window with the center frame at index W // 2."""
        h = self.convs(x.transpose(1, 2))
        return self.head(torch.cat(split_pool(h), dim=1))
