def train_one_epoch(net, optimizer, criterion, scheduler, trainloader, device):
    net.train()

    total_loss = 0.0

    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    scheduler.step()

    return total_loss / len(trainloader)
