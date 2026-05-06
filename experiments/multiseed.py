
import os
import numpy as np

seeds = [10,20,30,40,50]

means = []

os.makedirs(
    "results/statistics",
    exist_ok=True
)

for s in seeds:

    print(f"Seed {s}")

    os.system(
        f"python src/main.py --seed {s}"
    )

    acc = np.loadtxt(
        "results/tables/accuracy.csv",
        delimiter=","
    )

    means.append(np.mean(acc))

mean_acc = np.mean(means)
std_acc = np.std(means)

np.savetxt(
    "results/statistics/accuracy_mean.csv",
    [mean_acc],
    delimiter=","
)

np.savetxt(
    "results/statistics/accuracy_std.csv",
    [std_acc],
    delimiter=","
)

print("Mean:", mean_acc)
print("Std:", std_acc)
