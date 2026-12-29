import torch

from imageclassification.cutout import Cutout


def test_cutout_preserves_shape_and_modifies_in_place():
    img = torch.ones(3, 32, 32)
    out = Cutout(8)(img)

    assert out.shape == img.shape
    assert out is img


def test_cutout_zeros_a_single_rectangular_patch_on_all_channels():
    img = torch.ones(3, 32, 32)
    out = Cutout(8)(img)

    mask = out == 0

    assert torch.equal(mask[0], mask[1])
    assert torch.equal(mask[0], mask[2])

    spatial = mask[0]
    rows = spatial.any(dim=1).nonzero().flatten()
    cols = spatial.any(dim=0).nonzero().flatten()
    first_row, last_row = rows[0].item(), rows[-1].item()
    first_col, last_col = cols[0].item(), cols[-1].item()

    assert torch.equal(rows, torch.arange(first_row, last_row + 1))
    assert torch.equal(cols, torch.arange(first_col, last_col + 1))
    assert spatial.sum().item() == (last_row - first_row + 1) * (last_col - first_col + 1)
    assert 4 * 4 <= spatial.sum().item() <= 8 * 8


def test_cutout_leaves_untouched_pixels_unchanged():
    values = torch.arange(3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
    original = values.clone()
    out = Cutout(8)(values)

    untouched = out != 0

    assert torch.equal(out[untouched], original[untouched])
    assert (~untouched).any()
