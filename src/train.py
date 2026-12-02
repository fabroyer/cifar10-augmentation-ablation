"""Train the CNN on CIFAR-10"""
import argparse

import torch
from torch import nn

from src.data import get_dataloaders
from src.models.cnn import CNN

# Hyperparameters
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.01

# Experiment configuration
# AUGMENTATION = False
#AUGMENTATION = True
#MODEL_PATH = "results/cnn.pth"
#MODEL_PATH = "results/cnn_flip.pth"
#MODEL_PATH = "results/cnn_crop.pth"

def main():
    # Select the device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Select the augmentation from command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--augmentation",
        choices=["none", "flip", "crop"],
        default="none",
    )

    args = parser.parse_args()

    print(f"Using augmentation: {args.augmentation}")

    # Select model path
    model_path = {
        "none": "results/cnn.pth",
        "flip": "results/cnn_flip.pth",
        "crop": "results/cnn_crop.pth",
    }

    model_path = model_path[args.augmentation]

    # Load the data
    train_loader, val_loader, _, _= get_dataloaders(
        batch_size=BATCH_SIZE,
        augmentation_type=args.augmentation,
    )

    # Create the model
    model = CNN().to(device)

    # Loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training loop
    for epoch in range(EPOCHS):
        model.train()

        train_loss = 0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            # Forward pass
            logits = model(X)
            loss = loss_fn(logits, y)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Calculate metrics
            train_loss += loss.item() * X.size(0)
            predictions = logits.argmax(dim=1)
            train_correct += (predictions == y).sum().item()

        train_loss = train_loss / len(train_loader.dataset)
        train_accuracy = train_correct / len(train_loader.dataset)

        # Validation loop
        model.eval()

        val_loss = 0
        val_correct = 0

        with torch.inference_mode():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = loss_fn(logits, y)

                val_loss += loss.item() * X.size(0)
                predictions = logits.argmax(dim=1)
                val_correct += (predictions == y).sum().item()

        val_loss = val_loss / len(val_loader.dataset)
        val_accuracy = val_correct / len(val_loader.dataset)

        # Display result
        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train loss: {train_loss:.4f} "
            f"Train accuracy: {train_accuracy:.2%} "
            f"Validation loss: {val_loss:.4f} "
            f"Validation accuracy: {val_accuracy:.2%}"
        )

    # Save model.
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()