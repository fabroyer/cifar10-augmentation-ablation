"""Data loading for CIFAR-10"""

import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

# CIFAR-10 training dataset channel statistics (RGB), always the same values.
# Center and reduce pixels of each color. MEAN is the average and STD the deviation, the gap between pixels.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_dataloaders(batch_size=128, augmentation_type="none"):
    """
    Loads CIFAR-10 dataset and return train, val, test DataLoaders objects

    Parameters:
        batch_size (int): Number of images per batch.
        augmentation_type (str): Type of training augmentation.

    Returns:
        tuple:
            train_loader (DataLoader): Training data with the selected augmentation type.
            val_loader (DataLoader): Validation data without augmentation.
            test_loader (DataLoader): Test data without augmentation.
            classes (list): List of the 10 CIFAR-10 classes.

    """

    if augmentation_type not in ["flip", "crop", "none"]:
        raise ValueError("Unknown augmentation type")

    # Training transformations, pipeline we will apply to the dataset
    train_transform = []

    # 50% probability horizontal flip
    if augmentation_type == "flip":
        train_transform.append(transforms.RandomHorizontalFlip())

    # add 4 pixels around the picture, select randomly a 32 * 32 pixels area
    elif augmentation_type == "crop":
        train_transform.append(transforms.RandomCrop(32, padding=4))

    # convert pictures into tensors, use MEAN and STD
    train_transform.extend([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    # merge transformations
    train_transform = transforms.Compose(train_transform)

    # Validation and test transformations, new pipeline without augmentation here for evaluation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    # Load CIFAR 10 dataset, use train_transform
    train_data = datasets.CIFAR10(
        root='./data',
        train=True,
    download=True,
    transform=train_transform)

    # Validation with test_transform
    val_data = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=test_transform
    )

    # Use pictures from test dataset and not train dataset
    test_data = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )

    # Split training data
    train_size = 45000
    val_size = 5000

    # Split index between train and val, random seed to have the same data
    train_subset, val_subset = random_split(
        range(len(train_data)),
        [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
    )

    # get the 10 categories from CIFAR 10
    classes = train_data.classes

    # split dataset, not the same transformation
    train_data = Subset(train_data, train_subset.indices)
    val_data = Subset(val_data, val_subset.indices)

    # Data_Loader show how we use the data loaded by datasets
    # Shuffle just here to train randomly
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

# Test purpose, not executed when imported by train.py
if __name__ == '__main__':
    train_loader, val_loader, test_loader, classes = get_dataloaders(augmentation_type="crop")

    # X for pictures and y for labels from the batch
    X, y = next(iter(train_loader))
    print(classes)
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    print(X.shape, X.dtype, y.shape, y.dtype)