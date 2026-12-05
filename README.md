# CIFAR-10 Data Augmentation Ablation Study

## Overview

CIFAR-10 Data Augmentation Ablation Study is a Python project that explores the impact of data augmentation techniques on image classification performance using a Convolutional Neural Network (CNN).

The project uses the CIFAR-10 dataset and compares three training configurations: a baseline model without augmentation, Random Horizontal Flip, and Random Crop.
The goal is to evaluate how different augmentation techniques affect model accuracy and generalization.

## Results

Detailed experimental metrics are available in `results/metrics.csv`

The Random Horizontal Flip configuration achieved the highest test accuracy (57.96%), with a small improvement over the baseline (57.86%).
Random Crop achieved a lower test accuracy (53.65%).

The comparison is based on one training run per experiment.
The accuracy comparison chart is saved in `results/accuracy_comparison.png`.

![Accuracy Comparison](results/accuracy_comparison.png)

## Features

- Load and preprocess the CIFAR-10 dataset
- Build a CNN using PyTorch
- Train a baseline model without data augmentation
- Apply Random Horizontal Flip augmentation
- Apply Random Crop augmentation
- Evaluate models on validation and test datasets
- Save model weights and evaluation metrics
- Compare experimental results using CSV files and visualizations

## Tech Stack

- Python 3
- PyTorch
- Torchvision
- Pandas
- Matplotlib

## Installation

### Clone the Repository

```bash
git clone https://github.com/fabroyer/cifar10-augmentation-ablation.git
cd cifar10_augmentation_ablation
```

### Create and Activate Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Train the Models

Run the following commands to train each experiment:

```bash
python -m src.train --augmentation none
python -m src.train --augmentation flip
python -m src.train --augmentation crop
```

### Evaluate the Models

```bash
python -m src.evaluate
```

### Generate the Results Visualization

```bash
python -m src.plot_results
```
