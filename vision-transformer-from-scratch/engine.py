# engine.py
import torch

def train_step(model, data_loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0
    accuracy = 0
    for batch, (X, y) in enumerate(data_loader):
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        total_loss += loss.item()
        accuracy += (y_pred.argmax(1) == y).type(torch.float).sum().item()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    total_loss /= len(data_loader)
    accuracy /= len(data_loader.dataset)
    return total_loss, accuracy

def val_step(model, data_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    accuracy = 0
    with torch.inference_mode():
        for batch, (X, y) in enumerate(data_loader):
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            total_loss += loss.item()
            accuracy += (y_pred.argmax(1) == y).type(torch.float).sum().item()

    total_loss /= len(data_loader)
    accuracy /= len(data_loader.dataset)
    return total_loss, accuracy