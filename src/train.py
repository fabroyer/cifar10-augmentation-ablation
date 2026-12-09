"""Train the CNN on CIFAR-10"""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from src.data import get_dataloaders
from src.models.cnn import CNN

# Hyperparameters, 128 pictures at the same time
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.01

# CSV configuration
METRICS_PATH = Path("results/metrics.csv")
CSV_COLUMNS = [
    "experiment",
    "train_accuracy",
    "val_accuracy",
    "test_accuracy",
    "test_loss",
]

def main():
    # Select the device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Select the augmentation from the command line, argparse retrieves information from the terminal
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

    # Load the data from data.py get_dataloaders() function
    train_loader, val_loader, _, _= get_dataloaders(
        batch_size=BATCH_SIZE,
        augmentation_type=args.augmentation,
    )

    # Instance of CNN model
    model = CNN().to(device)

    # Loss function measures the difference between predictions and true labels
    # Optimizer modify weight (how important is a value) and bias (modify result) to reduce loss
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

        # X: images, y: labels
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            # Forward pass, loss show how far predictions are from good answers
            logits = model(X)
            loss = loss_fn(logits, y)

            # Backward pass and optimization
            # gradient to zero, a gradient show how weight and bias modify loss and what to do
            optimizer.zero_grad()
            # backpropagation, calculate gradients
            loss.backward()
            # with gradient, modify weight and bias
            optimizer.step()

            # Calculate metrics; * X.size if the last batch is smaller; argmax par the bigger logit; sum is adding True
            train_loss += loss.item() * X.size(0)
            predictions = logits.argmax(dim=1)
            train_correct += (predictions == y).sum().item()

        # Mean of loss and accuracy
        train_loss = train_loss / len(train_loader.dataset)
        train_accuracy = train_correct / len(train_loader.dataset)

        # Validation loop, same logic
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

        # Display result from epoch 1 to 10 and not 0 to 9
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

    # Save training and validation metrics
    save_training_metrics(
        args.augmentation,
        train_accuracy * 100,
        val_accuracy * 100,
    )

def save_training_metrics(experiment, train_accuracy, val_accuracy):
    """Save training and validation metrics to CSV file"""

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    # Read existing results
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", newline="") as file:
            rows = list(csv.DictReader(file))

    # Create the new experiment result
    new_row = {
        "experiment": experiment,
        "train_accuracy": f"{train_accuracy:.2f}",
        "val_accuracy": f"{val_accuracy:.2f}",
        "test_accuracy": "",
        "test_loss": "",
    }

    # Replace the experiment if it already exists, keep the others
    rows = [
        row for row in rows if row["experiment"] != experiment
    ]

    rows.append(new_row)

    # Write updated results
    with open(METRICS_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()