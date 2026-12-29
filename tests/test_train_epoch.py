import pytest
import torch
import torch.nn as nn

from imageclassification.train_epoch import train_one_epoch


class CountingScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def test_train_one_epoch_step_scheduler():
    torch.manual_seed(0)
    x = torch.randn(8, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    scheduler = CountingScheduler()

    loss = train_one_epoch(net, optimizer, criterion, scheduler, loader, "cpu")

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))
    assert loss > 0
    assert scheduler.steps == 1
    assert net.training


def test_train_one_epoch_returns_loss_and_updates_weights():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 0])

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    scheduler = CountingScheduler()

    net.eval()
    expected_loss = criterion(net(x), y).item()
    weights_before = net[1].weight.detach().clone()

    loss = train_one_epoch(net, optimizer, criterion, scheduler, loader, "cpu")

    assert loss == pytest.approx(expected_loss)
    assert not torch.equal(weights_before, net[1].weight)
    assert net.training
