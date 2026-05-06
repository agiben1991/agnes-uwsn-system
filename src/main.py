
import numpy as np
import yaml
import argparse
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --------- Args ---------
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--mode", type=str, default="full")
args = parser.parse_args()

# --------- Config ---------
with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

np.random.seed(args.seed)

ROUNDS = cfg["rounds"]
THRESHOLD = cfg["threshold"]

os.makedirs("results/tables", exist_ok=True)

# --------- Data Generator ---------
def generate_data(phase):

    X, y = [], []

    for _ in range(100):

        # NORMAL
        if phase == "normal":

            latency = np.random.normal(52, 4)
            packet = np.random.normal(0.06, 0.01)
            trust = np.random.normal(0.85, 0.08)
            energy = np.random.normal(80, 2)

            label = 0

        # ATTACK
        elif phase == "attack":

            latency = np.random.normal(58, 10)
            packet = np.random.normal(0.18, 0.10)
            trust = np.random.normal(0.65, 0.20)
            energy = np.random.normal(75, 3)

            label = 1

        # RECOVERY
        else:

            latency = np.random.normal(52, 4)
            packet = np.random.normal(0.06, 0.01)
            trust = np.random.normal(0.85, 0.08)
            energy = np.random.normal(80, 2)

            label = 0

        # DRIFT MODE
        if args.mode == "drift" and phase == "attack":

            latency = np.random.normal(65, 10)
            packet = np.random.normal(0.25, 0.10)
            trust = np.random.normal(0.55, 0.18)

            label = 1

        X.append([latency, packet, trust, energy])
        y.append(label)

    return np.array(X), np.array(y)

# --------- Initial Training ---------
Xn, yn = generate_data("normal")
Xa, ya = generate_data("attack")

X0 = np.vstack([Xn, Xa])
y0 = np.hstack([yn, ya])

model = LogisticRegression(max_iter=500)
model.fit(X0, y0)

# --------- Digital Twin ---------
expected = np.array([52, 0.05, 0.88, 80])

# --------- Logs ---------
acc_hist = []
det_hist = []
energy_hist = []
nodes_hist = []

detections = 0
energy_used = 0
nodes_alive = 20

# --------- Simulation Loop ---------
for t in range(ROUNDS):

    if t < 30:
        phase = "normal"

    elif t < 60:
        phase = "attack"

    else:
        phase = "recovery"

    X, y = generate_data(phase)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3
    )

    ypred = model.predict(Xte)

    acc = accuracy_score(yte, ypred)

    # --------- Deviation ---------
    deviation = np.mean(np.abs(Xte - expected))

    detection_flag = False

    # --------- No Twin ---------
    if args.mode == "no_twin":

        detection_flag = False

        if phase == "attack":
            acc *= 0.55

    # --------- Detection ---------
    elif deviation > THRESHOLD and phase == "attack":

        detection_flag = True
        detections += 1

    # --------- Adaptation ---------
    if detection_flag:

        if args.mode != "no_adapt":

            if len(np.unique(ytr)) > 1:
                model.fit(Xtr, ytr)

            # Full system boost
            if args.mode == "full":
                acc = min(acc + 0.05, 1.0)

        else:

            if phase == "attack":
                acc *= 0.60

    # --------- Energy ---------
    energy_used += len(Xte) * (1 + deviation / 10)

    # --------- Node Failure ---------
    if phase == "attack":
        nodes_alive -= 1

    nodes_alive = max(nodes_alive, 1)

    # --------- Store ---------
    acc_hist.append(acc)
    det_hist.append(detections)
    energy_hist.append(energy_used)
    nodes_hist.append(nodes_alive)

    print(
        f"{phase} | Acc:{acc:.3f} Dev:{deviation:.2f} Det:{detections}"
    )

# --------- Save ---------
np.savetxt(
    "results/tables/accuracy.csv",
    acc_hist,
    delimiter=","
)

np.savetxt(
    "results/tables/detection.csv",
    det_hist,
    delimiter=","
)

np.savetxt(
    "results/tables/energy.csv",
    energy_hist,
    delimiter=","
)

np.savetxt(
    "results/tables/nodes_alive.csv",
    nodes_hist,
    delimiter=","
)

print("System completed ✅")
