
import numpy as np
import os
import pandas as pd

modes = ["full", "no_adapt", "no_twin"]

res = {}

os.makedirs("results/ablation", exist_ok=True)

for m in modes:

    print(f"Running {m}")

    os.system(
        f"python src/main.py --mode {m}"
    )

    acc = np.loadtxt(
        "results/tables/accuracy.csv",
        delimiter=","
    )

    res[m] = np.mean(acc)

df = pd.DataFrame(
    list(res.items()),
    columns=["Mode", "Accuracy"]
)

df.to_csv(
    "results/ablation/comparison_table.csv",
    index=False
)

print(res)
