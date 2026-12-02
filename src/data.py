"""Data loading for CIFAR-10"""

import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

# CIFAR-10 training dataset channel statistics (RGB), always the same values.
# Center and reduce pixels of each color. MEAN is the average and STD the deviation, the gap between pixels.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_dataloaders(batch_size=128, augmentation_type="none"):
    """Loads CIFAR-10 dataset and return train, val, test Dataloader objects"""

    if augmentation_type not in ["flip", "crop", "none"]:
        raise ValueError("Unknown augmentation type")

    # Training transformations
    train_transform = []

    if augmentation_type == "flip":
        train_transform.append(transforms.RandomHorizontalFlip())

    elif augmentation_type == "crop":
        train_transform.append(transforms.RandomCrop(32, padding=4))

    train_transform.extend([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    train_transform = transforms.Compose(train_transform)

    # Validation and test transformations
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    train_data = datasets.CIFAR10(
        root='./data',
        train=True,
    download=True,
    transform=train_transform)

    val_data = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=test_transform
    )

    test_data = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )

    # Split training data
    train_size = 45000
    val_size = 5000

    train_subset, val_subset = random_split(
        range(len(train_data)),
        [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
    )

    classes = train_data.classes

    train_data = Subset(train_data, train_subset.indices)
    val_data = Subset(val_data, val_subset.indices)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
    )

    return train_loader, val_loader, test_loader, classes

if __name__ == '__main__':
    train_loader, val_loader, test_loader, classes = get_dataloaders(augmentation_type="crop")

    X, y = next(iter(train_loader))
    print(classes)
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    print(X.shape, X.dtype, y.shape, y.dtype)