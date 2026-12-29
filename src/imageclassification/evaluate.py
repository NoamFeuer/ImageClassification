import torch

def evaluate_net(net, loader, device, use_tta=True):
    correct = 0
    total = 0

    with torch.no_grad():
        net.eval()

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if use_tta:
                probs = (net(images).softmax(dim=1) + net(images.flip(-1)).softmax(dim=1)) / 2
            else:
                probs = net(images).softmax(dim=1)
            predicted = probs.argmax(dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100.0 * correct / total
