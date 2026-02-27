# train.py
import torch
from torch import nn
from torchsummary import summary

import config
from data_setup import create_dataloaders
from models.vit import VisionTransformer
from engine import train_step, val_step

def main():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get data
    train_loader, val_loader = create_dataloaders()

    # Initialize model
    model = VisionTransformer(
        num_channels=config.NUM_CHANNELS,
        patch_size=config.PATCH_SIZE,
        embedding_dim=config.EMBEDDING_DIM,
        num_heads=config.NUM_HEADS,
        num_transformer_blocks=config.NUM_TRANSFORMER_BLOCKS,
        mlp_dim=config.MLP_DIM,
        num_classes=config.NUM_CLASSES,
        num_patches=config.NUM_PATCHES
    ).to(device)

    # Print model summary (optional)
    summary(model, (config.NUM_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE))

    # Setup Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Training Loop
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch: {epoch}")
        train_loss, train_accuracy = train_step(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = val_step(model, val_loader, criterion, device)
        
        print(f"train loss: {train_loss:.4f} | train accuracy: {train_accuracy:.4f} | val loss: {val_loss:.4f} | val accuracy: {val_accuracy:.4f}")

if __name__ == "__main__":
    main()