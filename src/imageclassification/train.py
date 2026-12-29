import argparse
import random
from pathlib import Path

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
EPOCHS = 300
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description="Train a ResNet on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", type=Path, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Assign device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "cifar10_resnet_best.pt"
    checkpoint_path = args.output_dir / "checkpoint.pt"

    # Define model
    net = Net().to(device)

    # Data Organization
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize, Cutout(8)])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])

    full_trainset = torchvision.datasets.CIFAR10(root=str(args.data_dir), train=True, download=True, transform=train_transform)
    val_base = torchvision.datasets.CIFAR10(root=str(args.data_dir), train=True, download=True, transform=test_transform)

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(full_trainset), generator=generator).tolist()
    val_idx = indices[:args.val_size]
    train_idx = indices[args.val_size:]

    trainset = data.Subset(full_trainset, train_idx)
    valset = data.Subset(val_base, val_idx)
    trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    testset = torchvision.datasets.CIFAR10(root=str(args.data_dir), train=False, download=True, transform=test_transform)
    testloader = data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    # Defining Loss Function and Optimizer (and "scheduler"?)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_val_acc = 0.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best val acc: {best_val_acc:.2f}%)")

    # Training!
    pbar = tqdm.tqdm(range(start_epoch, args.epochs))
    for epoch in pbar:
        train_loss = train_one_epoch(net, optimizer, criterion, scheduler, trainloader, device)
        val_acc = evaluate_net(net, valloader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), best_path)

        if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
            }, checkpoint_path)

        pbar.set_description(f"Epoch {epoch + 1}/{args.epochs}")
        pbar.set_postfix(loss=f"{train_loss:.4f}", val_acc=f"{val_acc:.2f}%", best=f"{best_val_acc:.2f}%")

    print('Finished Training')

    # Calculate precision
    test_acc = evaluate_net(net, testloader, device)
    print(f"Accuracy of the network on the 10000 test images: {test_acc:.2f}%")

    # Save the model
    torch.save(net.state_dict(), args.output_dir / "cifar10_resnet.pt")


if __name__ == "__main__":
    main()
