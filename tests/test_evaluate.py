import torch
import torch.nn as nn

from imageclassification.evaluate import evaluate_net


class ConstantLogitsModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, x):
        return self.logits.unsqueeze(0).repeat(x.size(0), 1)


class CornerModel(nn.Module):
    def __init__(self, size=8, channels=3):
        super().__init__()
        self.linear = nn.Linear(channels * size * size, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.zero_()
            top_left = [c * size * size for c in range(channels)]
            top_right = [c * size * size + (size - 1) for c in range(channels)]
            self.linear.weight[1, top_left] = 1.0
            self.linear.weight[0, top_right] = 4.0 / 3.0

    def forward(self, x):
        return self.linear(x.flatten(1))


def make_loader(images, labels):
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, labels), batch_size=2)


def test_evaluate_net_reports_perfect_accuracy_in_eval_mode():
    images = torch.zeros(4, 3, 8, 8)
    labels = torch.zeros(4, dtype=torch.long)
    loader = make_loader(images, labels)
    model = ConstantLogitsModel(torch.tensor([2.0, 0.0, 0.0]))
    model.train()

    accuracy = evaluate_net(model, loader, "cpu")

    assert accuracy == 100.0
    assert not model.training


def test_evaluate_net_reports_partial_accuracy():
    images = torch.zeros(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 0, 1])
    loader = make_loader(images, labels)
    model = ConstantLogitsModel(torch.tensor([2.0, 0.0, 0.0]))

    accuracy = evaluate_net(model, loader, "cpu")

    assert accuracy == 50.0


def test_evaluate_net_tta_averages_original_and_flipped_predictions():
    images = torch.zeros(2, 3, 8, 8)
    images[:, :, 0, 0] = 1.0
    labels = torch.ones(2, dtype=torch.long)
    loader = make_loader(images, labels)
    model = CornerModel()

    without_tta = evaluate_net(model, loader, "cpu", use_tta=False)
    with_tta = evaluate_net(model, loader, "cpu", use_tta=True)

    assert without_tta == 100.0
    assert with_tta == 0.0
