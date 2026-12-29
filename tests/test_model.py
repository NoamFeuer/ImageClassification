import pytest
import torch

from imageclassification.model import BasicBlock, Net


def test_net_output_shape():
    net = Net()
    out = net(torch.randn(4, 3, 32, 32))

    assert out.shape == (4, 10)


def test_net_gradients_reach_all_parameters():
    net = Net()
    loss = net(torch.randn(2, 3, 32, 32)).sum()
    loss.backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"


@pytest.mark.parametrize(
    "in_channels, out_channels, stride",
    [
        (64, 64, 1),   # identity shortcut
        (64, 128, 1),  # channel projection, same resolution
        (64, 128, 2),  # channel projection + downsampling
    ],
)
def test_basic_block_output_shape(in_channels, out_channels, stride):
    block = BasicBlock(in_channels, out_channels, stride)
    x = torch.randn(2, in_channels, 16, 16)
    out = block(x)

    assert out.shape == (2, out_channels, 16 // stride, 16 // stride)
