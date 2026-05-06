
import numpy as np
import matplotlib.pyplot as plt

mean = np.loadtxt(
    "results/statistics/accuracy_mean.csv",
    delimiter=","
)

std = np.loadtxt(
    "results/statistics/accuracy_std.csv",
    delimiter=","
)

plt.figure(figsize=(5,5))

plt.errorbar(
    [1],
    [mean],
    yerr=[std],
    fmt='o'
)

plt.title("Accuracy Error Bar")

plt.savefig(
    "results/plots/accuracy_with_error.png"
)

print("Plot saved ✅")
