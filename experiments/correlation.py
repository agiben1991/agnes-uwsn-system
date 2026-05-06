
import numpy as np
import pandas as pd
import os

acc = np.loadtxt(
    "results/tables/accuracy.csv",
    delimiter=","
)

det = np.loadtxt(
    "results/tables/detection.csv",
    delimiter=","
)

energy = np.loadtxt(
    "results/tables/energy.csv",
    delimiter=","
)

df = pd.DataFrame({
    "Accuracy": acc,
    "Detection": det,
    "Energy": energy
})

corr = df.corr()

corr.to_csv(
    "results/analysis/correlation_matrix.csv"
)

print(corr)
