"""
Convolutional Neural Network model for CIFAR-10 image classification.

This CNN uses two convolutional layers to extract visual features
and a linear classifier to produce scores for the CIFAR-10 classes.
"""

import torch
from torch import nn

class CNN(nn.Module):
    def __init__(self):
        # access to nn.Module
        super().__init__()

        # Convolutional to analyze some data like pictures
        # nn.Sequential : multiple layers in the same block
        # Conv2d : 3 input channels (RGB), convolutional filters 3*3 pixels
        # ReLU : non-linear activation function, negative value to zero
        # MaxPool2d : reduces spatial dimensions, keep the highest value in each small window
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # learn more complex patterns from the first convolution
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # classifier : give a prediction within the 10 classes
        # Flatten : create one vector
        # Linear : create 10 logits
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 10),
        )

    # Define how data cross the NN (forward pass), x for the data
    def forward(self, x):
        x = self.conv_block(x)
        x = self.classifier(x)
        return x