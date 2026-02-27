# data_setup.py
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import datasets
import config

def create_dataloaders():
    transformation_operation = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transformation_operation)
    val_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transformation_operation)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader