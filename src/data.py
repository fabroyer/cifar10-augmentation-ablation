"""Data loading for CIFAR-10"""
from os.path import splitdrive

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# CIFAR-10 training dataset channel statistics (RGB), always the same values.
# Center and reduce pixels of each color. MEAN is the average and STD the deviation, the gap between pixels.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_dataloaders(batch_size=128):
    """Loads CIFAR-10 dataset and return train, val, test Dataloader objects"""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    train_data = datasets.CIFAR10(
        root='./data',
        train=True,
    download=True,
    transform=transform)

    test_data = datasets.CIFAR10(
        root='data',
        train=False,
        download=True,
        transform=transform
    )

    train_size = 45000
    val_size = 5000

    train_data, val_data = random_split(
        train_data,
        [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
    )

    train_loader = (DataLoader
        (train_data,
        batch_size=batch_size,
        shuffle=True)
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
    )

    return train_loader, val_loader, test_loader, train_data.dataset.classes

if __name__ == '__main__':
    train_loader, val_loader, test_loader, classes = get_dataloaders()

    X, y = next(iter(train_loader))
    print(classes)
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    print(X.shape, X.dtype, y.shape, y.dtype)