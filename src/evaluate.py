"""Stage 4 evaluation: held-out confusion matrix and per-class metrics.

    python -m src.evaluate

Produces:
    results/confusion_matrix.csv     raw counts on the held-out test set
    results/metrics.json             accuracy, per-class precision/recall
    results/test_predictions.csv     per-sample predictions and probabilities
    results/figures/stage4_confusion_matrix.png
    results/figures/stage4_training_history.png

The confusion matrix produced here is the sole input to the probabilistic
abstraction in Stage 5. Note that accuracy is reported but is NOT the
assurance result: a model can be accurate on average and still fail in the
specific way that drives the system into an unsafe state.
"""

from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.config import DATA_PROCESSED, FIGURES, MODELS, RESULTS
from src.model import CLASS_NAMES, BatteryClassifier


def load_artifacts():
    """Load the trained model, scaler and the stored split."""
    model = BatteryClassifier()
    model.load_state_dict(torch.load(MODELS / "battery_classifier.pt"))
    model.eval()

    with open(MODELS / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    split = dict(np.load(DATA_PROCESSED / "splits.npz"))
    return model, scaler, split


def evaluate(model, scaler, X, y):
    """Return predictions, probabilities and the confusion matrix."""
    Xs = torch.tensor(scaler.transform(X), dtype=torch.float32)
    probs = model.predict_proba(Xs).numpy()
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(y, preds, labels=[0, 1, 2])
    return preds, probs, cm


def plot_confusion(cm: np.ndarray, path) -> None:
    normalised = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, title, fmt in (
        (axes[0], cm, "Counts", "d"),
        (axes[1], normalised, "Row-normalised (this becomes alpha)", ".3f"),
    ):
        im = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_xlabel("predicted state")
        ax.set_ylabel("true state")
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                value = format(data[i, j], fmt)
                colour = "white" if data[i, j] > data.max() * 0.6 else "black"
                ax.text(j, i, value, ha="center", va="center", color=colour)
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle("Stage 4: held-out confusion matrix", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_history(path) -> None:
    history_file = RESULTS / "training_history.json"
    if not history_file.exists():
        return
    with open(history_file) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history["val_accuracy"], color="#2ca02c")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Validation accuracy")

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    model, scaler, split = load_artifacts()

    X_test, y_test = split["X_test"], split["y_test"]
    preds, probs, cm = evaluate(model, scaler, X_test, y_test)

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )
    cm_df.to_csv(RESULTS / "confusion_matrix.csv")

    report = classification_report(
        y_test, preds, target_names=list(CLASS_NAMES),
        output_dict=True, zero_division=0,
    )
    accuracy = float((preds == y_test).mean())

    metrics = {
        "n_test": int(len(y_test)),
        "accuracy": round(accuracy, 4),
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall": round(report[name]["recall"], 4),
                "f1": round(report[name]["f1-score"], 4),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "mean_max_confidence": round(float(probs.max(axis=1).mean()), 4),
        "double_jump_errors": {
            # The safety-critical confusions for SoH: mistaking a worn-out
            # cell for a healthy one (NEAR_EOL -> HEALTHY) lets the manager
            # over-stress an aged cell; the reverse retires a good cell early.
            "true_HEALTHY_pred_NEAR_EOL": int(cm[0, 2]),
            "true_NEAR_EOL_pred_HEALTHY": int(cm[2, 0]),
        },
    }
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({
        "true_state": y_test,
        "predicted_state": preds,
        "p_HEALTHY": probs[:, 0],
        "p_DEGRADED": probs[:, 1],
        "p_NEAR_EOL": probs[:, 2],
        "max_confidence": probs.max(axis=1),
        "correct": preds == y_test,
    }).to_csv(RESULTS / "test_predictions.csv", index=False)

    plot_confusion(cm, FIGURES / "stage4_confusion_matrix.png")
    plot_history(FIGURES / "stage4_training_history.png")

    print(f"Test set size:  {metrics['n_test']}")
    print(f"Accuracy:       {metrics['accuracy']:.3f}")
    print()
    print("Confusion matrix (counts):")
    print(cm_df.to_string())
    print()
    print("Row-normalised (the Stage 5 abstraction alpha):")
    print((cm_df.div(cm_df.sum(axis=1), axis=0)).round(3).to_string())
    print()
    print("Per-class recall:")
    for name in CLASS_NAMES:
        print(f"  {name:<7} {metrics['per_class'][name]['recall']:.3f}")
    print()
    print("Double-jump errors (the safety-critical ones):")
    print(f"  true HEALTHY  predicted NEAR_EOL: {metrics['double_jump_errors']['true_HEALTHY_pred_NEAR_EOL']}")
    print(f"  true NEAR_EOL predicted HEALTHY:  {metrics['double_jump_errors']['true_NEAR_EOL_pred_HEALTHY']}")
    print()
    print(f"Wrote {RESULTS / 'confusion_matrix.csv'}")
    print(f"Wrote {RESULTS / 'metrics.json'}")
    print(f"Wrote {RESULTS / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
