
from scipy.stats import ttest_ind
import numpy as np, os

os.system("python src/main.py --mode full")
full = np.loadtxt("results/tables/accuracy.csv")

os.system("python src/main.py --mode no_adapt")
no_adapt = np.loadtxt("results/tables/accuracy.csv")

t,p = ttest_ind(full, no_adapt)

import os
os.makedirs("results/statistics", exist_ok=True)
with open("results/statistics/p_values.txt","w") as f:
    f.write(f"p-value: {p}")

print("p-value:", p)
