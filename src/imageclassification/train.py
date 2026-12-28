import torch
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import torch.utils.data as data
import torch.nn as nn
import tqdm
from imageclassification.model import Net
from imageclassification.cutout import Cutout
from imageclassification.train_epoch import train_one_epoch
from imageclassification.evaluate import evaluate_net


# HYPERPARAMETERS
EPOCHS = 150
BATCH_SIZE = 128
LEARNING_RATE = 0.001


def main():
    # Assign device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # Define model
    net = Net().to(device)

    # Data Organization
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), Cutout(8)])
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    trainloader = data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    testloader = data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # Defining Loss Function and Optimizer (and "scheduler"?)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Training!
    for epoch in tqdm.tqdm(range(EPOCHS)):
        train_one_epoch(net, optimizer, criterion, scheduler, trainloader, device)

    print('Finished Training')

    # Calculate precision
    evaluate_net(net, testloader, device)

    # Save the model
    torch.save(net.state_dict(), "models/cifar10_resnet.pt")

if __name__ == "__main__":
    main()
