"""Evaluate the CNN on CIFAR-10 test set."""

import torch
from torch import nn

from src.data import get_dataloaders
from src.models.cnn import CNN

def evaluate(model, data_loader, loss_fn, device):
    """Calculate loss and accuracy"""

    model.eval()

    total_loss = 0
    total_correct = 0

    # Evaluation loop
    with torch.inference_mode():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)

            total_loss += loss.item() * X.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == y).sum().item()

    average_loss = total_loss / len(data_loader.dataset)
    accuracy = total_correct / len(data_loader.dataset)

    return average_loss, accuracy

def main():
    # Select the device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the data
    _, _, test_loader, _= get_dataloaders()

    models = {
        "Baseline -": "results/cnn.pth",
        "Horizontal Flip -": "results/cnn_flip.pth",
        "Random crop -": "results/cnn_crop.pth",
    }

    # Loss function
    loss_fn = nn.CrossEntropyLoss()

    for name, model_path in models.items():
        # Create the model
        model = CNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))

        # Evaluate the model
        test_loss, test_accuracy = evaluate(model, test_loader, loss_fn, device)

        # Display result
        print(
            f"{name}"
            f"Test loss: {test_loss:.4f} "
            f"Test accuracy: {test_accuracy:.2%} "
        )

if __name__ == "__main__":
    main()