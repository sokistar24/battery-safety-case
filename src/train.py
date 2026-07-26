"""Stage 4: train the battery state classifier.

    python -m src.train

Produces:
    models/battery_classifier.pt   trained weights
    models/scaler.pkl              fitted feature scaler
    data/processed/splits.npz      the exact train/val/test split used
    results/training_history.json  loss curves

The split is saved rather than recomputed so that every later stage
(confusion matrix, abstraction, guard, distribution shift) evaluates on
exactly the same held-out data. Reusing a stored split is an assurance
requirement, not a convenience: the evidence must refer to one fixed
test set.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    FEATURES,
    MODELS,
    RANDOM_SEED,
    RESULTS,
    TEST_FRACTION,
    VAL_FRACTION,
)
from src.model import CLASS_NAMES, BatteryClassifier

MAX_EPOCHS = 400
PATIENCE = 30           # early-stopping patience, in epochs
LEARNING_RATE = 0.01
BATCH_SIZE = 128


def load_and_split(seed: int = RANDOM_SEED):
    """Stratified 70/15/15 split of the raw dataset."""
    df = pd.read_csv(DATA_PROCESSED / "battery_cycles.csv")

    X = df[list(FEATURES)].to_numpy(dtype=np.float32)
    y = df["battery_state"].to_numpy(dtype=np.int64)   # 0=LOW,1=NORMAL,2=HIGH
    ids = df["sample_id"].to_numpy()

    # First split off the test set, then carve validation out of the rest.
    rel_val = VAL_FRACTION / (1.0 - TEST_FRACTION)
    X_rest, X_test, y_rest, y_test, id_rest, id_test = train_test_split(
        X, y, ids, test_size=TEST_FRACTION, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_rest, y_rest, id_rest, test_size=rel_val,
        stratify=y_rest, random_state=seed,
    )

    return {
        "X_train": X_train, "y_train": y_train, "id_train": id_train,
        "X_val": X_val, "y_val": y_val, "id_val": id_val,
        "X_test": X_test, "y_test": y_test, "id_test": id_test,
    }


def train(seed: int = RANDOM_SEED, verbose: bool = True):
    torch.manual_seed(seed)
    np.random.seed(seed)

    split = load_and_split(seed)

    # Fit the scaler on TRAINING DATA ONLY. Fitting on the full dataset
    # would leak test-set statistics into the model.
    scaler = StandardScaler().fit(split["X_train"])

    Xtr = torch.tensor(scaler.transform(split["X_train"]), dtype=torch.float32)
    Xva = torch.tensor(scaler.transform(split["X_val"]), dtype=torch.float32)
    ytr = torch.tensor(split["y_train"])
    yva = torch.tensor(split["y_val"])

    model = BatteryClassifier()
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val = float("inf")
    best_state = None
    epochs_without_improvement = 0
    n = len(Xtr)

    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0

        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            optimiser.zero_grad()
            loss = criterion(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(idx)

        train_loss = epoch_loss / n

        model.eval()
        with torch.no_grad():
            val_logits = model(Xva)
            val_loss = criterion(val_logits, yva).item()
            val_acc = (val_logits.argmax(dim=1) == yva).float().mean().item()

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_accuracy"].append(round(val_acc, 5))

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                if verbose:
                    print(f"Early stopping at epoch {epoch} "
                          f"(no improvement for {PATIENCE} epochs)")
                break

        if verbose and epoch % 25 == 0:
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  "
                  f"val {val_loss:.4f}  val_acc {val_acc:.3f}")

    # Restore the best weights, not the last ones.
    model.load_state_dict(best_state)
    return model, scaler, split, history


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    model, scaler, split, history = train()

    torch.save(model.state_dict(), MODELS / "battery_classifier.pt")
    with open(MODELS / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    np.savez(DATA_PROCESSED / "splits.npz", **split)
    with open(RESULTS / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    best_epoch = int(np.argmin(history["val_loss"]))
    print()
    print(f"Model parameters:  {model.n_parameters()}")
    print(f"Epochs run:        {len(history['val_loss'])}")
    print(f"Best epoch:        {best_epoch}")
    print(f"Best val loss:     {history['val_loss'][best_epoch]:.4f}")
    print(f"Val accuracy:      {history['val_accuracy'][best_epoch]:.3f}")
    print(f"Split sizes:       train {len(split['y_train'])}, "
          f"val {len(split['y_val'])}, test {len(split['y_test'])}")
    print(f"Classes:           {CLASS_NAMES}")
    print()
    print(f"Saved model to     {MODELS / 'battery_classifier.pt'}")
    print(f"Saved scaler to    {MODELS / 'scaler.pkl'}")
    print(f"Saved split to     {DATA_PROCESSED / 'splits.npz'}")


if __name__ == "__main__":
    main()
