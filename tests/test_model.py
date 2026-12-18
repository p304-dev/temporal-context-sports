import torch

from src import model


def _n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_e8_param_count_and_output_shape_independent_of_window():
    """E8 (R7, R8): one model serves W = 1 and W = 129 with the same parameters and 17 logits."""
    torch.manual_seed(0)
    m = model.SpotNet()
    n = _n_params(m)
    for w in (1, 9, 129):
        assert m(torch.randn(4, w, 512)).shape == (4, 17)
    assert _n_params(m) == n == _n_params(model.SpotNet())


def test_e3_w1_pooled_halves_equal_center_frame():
    """E3 (R7): with W = 1 both pooled halves are the center frame's conv output."""
    h = torch.randn(2, 8, 1)
    before, after = model.split_pool(h)
    assert torch.equal(before, h[:, :, 0]) and torch.equal(after, h[:, :, 0])


def test_r7_split_pool_center_in_both_halves():
    """R7: max over offsets <= 0 and, separately, >= 0; the center frame is in both."""
    h = torch.tensor([[[1.0, 5.0, 2.0, 0.0, 3.0]]])  # offsets -2..2, center value 2
    before, after = model.split_pool(h)
    assert before.item() == 5.0 and after.item() == 3.0
    h = torch.tensor([[[0.0, 0.0, 9.0, 0.0, 0.0]]])
    before, after = model.split_pool(h)
    assert before.item() == after.item() == 9.0
