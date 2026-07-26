"""Diagnostic: how separable is the real SoH problem, and what would make it
a useful (non-vacuous) assurance case? Run from the project root:

    python probe_separability.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.config import FEATURES

df = pd.read_csv("data/processed/battery_cycles.csv")
X = df[list(FEATURES)].to_numpy(float)
y = df["battery_state"].to_numpy()

print(f"Samples: {len(y)}, class counts: {np.bincount(y)}\n")

# 1. How does measurement noise reduce accuracy?
Xs = StandardScaler().fit_transform(X)
print("Effect of measurement noise on 3-fold CV accuracy:")
print(f"{'noise sd':>10}{'CV accuracy':>14}")
for noise in [0.0, 0.3, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0]:
    accs = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        Xn = Xs + rng.normal(0, noise, Xs.shape)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        accs.append(cross_val_score(clf, Xn, y, cv=3).mean())
    print(f"{noise:>10.1f}{np.mean(accs):>14.3f}")

# 2. Which features are the strongest capacity proxies? Drop each, see impact.
print("\nAccuracy dropping each feature (lower = feature was important):")
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
base_acc = cross_val_score(base, Xs, y, cv=3).mean()
print(f"{'all features':>22}: {base_acc:.3f}")
for f in FEATURES:
    cols = [c for c in FEATURES if c != f]
    Xd = StandardScaler().fit_transform(df[cols].to_numpy(float))
    acc = cross_val_score(base, Xd, y, cv=3).mean()
    print(f"{'without ' + f:>22}: {acc:.3f}")
