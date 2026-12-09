"""Plot the results of the augmentation experiments."""

import pandas as pd
import matplotlib.pyplot as plt

# Load metrics
df = pd.read_csv("results/metrics.csv")

# Select accuracy columns
df = df.set_index("experiment")[
    ["train_accuracy", "val_accuracy", "test_accuracy"]
]

# Create the bar chart
df.plot(kind="bar", figsize=(8, 5))

plt.title("CIFAR-10 - Augmentation comparison")
plt.ylabel("Accuracy (%)")
plt.xlabel("Experiment")
# Set the y-axis limits from 0 to 100
# Keep x-axis labels horizontal.
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.legend(["Train", "Validation", "Test"])
plt.tight_layout()

# Save and display
plt.savefig("results/accuracy_comparison.png")
plt.show()