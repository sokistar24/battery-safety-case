"""Stage 9 (adapted): the confidence-based runtime guard.

The guard rejects low-confidence classifier predictions and hands them to a
fail-safe (a gentle default charge policy), keeping only confident ones. This
is the paper's run-time guard and the supervisor of the presentation: filter
likely-wrong perception, fall back when unsure.

Key quantities:
    beta            acceptance rate - fraction of inputs clearing the
                    confidence threshold. 1 - beta is how often the system
                    falls back to the fail-safe.
    alpha_guarded   the abstraction rebuilt from ONLY accepted inputs (the
                    paper's conditional abstraction alpha_true). If the
                    guard's premise holds - confident predictions are more
                    accurate - alpha_guarded has less error mass, so the
                    closed-loop risk falls.

The premise is not guaranteed. In the tinysafe prototype it FAILED for the
squeezed middle band (confidence was anti-correlated with correctness
there). The direct analogue here is DEGRADED, the middle SoH band with the
lowest recall. The per-band statistics below reveal whether the guard's
premise holds for each band on real data.

    python -m src.guard
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np
import pandas as pd

from src.abstraction import build_abstraction, validate_abstraction
from src.config import RESULTS
from src.model import CLASS_NAMES

N_BANDS = 3
OPERATING_BANDS = tuple(range(N_BANDS))     # 0=HEALTHY, 1=DEGRADED, 2=NEAR_EOL

# Default confidence threshold. Chosen (as in tinysafe) to sit above chance
# (1/3) with headroom; the sweep finds the defensible operating point.
DEFAULT_THRESHOLD = 0.70


def load_predictions(path=None) -> pd.DataFrame:
    path = path or (RESULTS / "test_predictions.csv")
    df = pd.read_csv(path)
    required = {"true_state", "predicted_state", "max_confidence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"test_predictions.csv missing columns {missing}. Re-run "
            "src.evaluate, which writes per-sample confidence."
        )
    return df


def acceptance_rate(df: pd.DataFrame, threshold: float) -> float:
    """beta: fraction of predictions clearing the confidence threshold."""
    return float((df["max_confidence"] >= threshold).mean())


def guarded_confusion_matrix(df: pd.DataFrame, threshold: float) -> np.ndarray:
    """Confusion matrix from only accepted (confident) predictions."""
    accepted = df[df["max_confidence"] >= threshold]
    cm = np.zeros((N_BANDS, N_BANDS), dtype=int)
    for _, row in accepted.iterrows():
        cm[int(row["true_state"]), int(row["predicted_state"])] += 1
    return cm


def guard_statistics(df: pd.DataFrame, threshold: float) -> dict:
    """Per-band acceptance and accuracy, accepted versus rejected.

    The premise the guard rests on is that accepted (confident) predictions
    are more accurate than rejected ones. This is where that premise is
    tested per band - and where the DEGRADED band may reveal the same
    confidence/correctness breakdown the tinysafe NORMAL band did.
    """
    stats = {}
    for band in OPERATING_BANDS:
        sub = df[df["true_state"] == band]
        accepted = sub[sub["max_confidence"] >= threshold]
        rejected = sub[sub["max_confidence"] < threshold]

        def accuracy(frame):
            if len(frame) == 0:
                return None
            return float((frame["predicted_state"] == frame["true_state"]).mean())

        stats[CLASS_NAMES[band]] = {
            "n_total": int(len(sub)),
            "n_accepted": int(len(accepted)),
            "acceptance_rate": (float(len(accepted) / len(sub))
                                if len(sub) else 0.0),
            "accuracy_accepted": accuracy(accepted),
            "accuracy_rejected": accuracy(rejected),
            "accuracy_overall": accuracy(sub),
        }
    return stats


def threshold_sweep(df: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    """beta and accepted-set accuracy across thresholds.

    Shows the tension: as the threshold rises, accepted accuracy improves
    but beta falls (more fallback). The sweep locates a defensible operating
    point rather than guessing it.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.34, 1.001, 0.02), 3)
    rows = []
    for tau in thresholds:
        accepted = df[df["max_confidence"] >= tau]
        n = len(accepted)
        acc = (float((accepted["predicted_state"] == accepted["true_state"]).mean())
               if n else None)
        rows.append({
            "threshold": float(tau),
            "acceptance_rate": float(n / len(df)),
            "n_accepted": int(n),
            "accuracy_accepted": acc,
        })
    return pd.DataFrame(rows)


def build_guarded_abstraction(df: pd.DataFrame, threshold: float):
    """Return (alpha_guarded, beta, guarded_confusion_matrix)."""
    cm = guarded_confusion_matrix(df, threshold)
    empty = np.where(cm.sum(axis=1) == 0)[0]
    if len(empty):
        names = [CLASS_NAMES[i] for i in empty]
        raise ValueError(
            f"threshold {threshold} too high: no accepted predictions for "
            f"true band(s) {names}. The guarded abstraction is undefined; "
            "lower the threshold or gather more data."
        )
    alpha = build_abstraction(cm)
    validate_abstraction(alpha)
    beta = acceptance_rate(df, threshold)
    return alpha, beta, cm


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        df = load_predictions()
    except FileNotFoundError as exc:
        print(f"{exc}\nRun  python -m src.evaluate  first.")
        return

    tau = DEFAULT_THRESHOLD
    print(f"Confidence guard at threshold tau = {tau}\n")

    beta = acceptance_rate(df, tau)
    print(f"Acceptance rate beta : {beta:.3f} "
          f"({beta:.0%} accepted, {1 - beta:.0%} to fail-safe)\n")

    print("Per-band premise check (does confidence track correctness?)")
    header = (f"{'band':<10}{'accept':>8}{'acc(acc)':>10}"
              f"{'acc(rej)':>10}{'acc(all)':>10}   premise")
    print(header)
    print("-" * len(header))
    stats = guard_statistics(df, tau)
    for band in OPERATING_BANDS:
        s = stats[CLASS_NAMES[band]]
        aa = s["accuracy_accepted"]
        ar = s["accuracy_rejected"]
        ov = s["accuracy_overall"]
        # Premise holds if accepted are at least as accurate as rejected.
        if aa is None or ar is None:
            verdict = "n/a"
        elif aa >= ar:
            verdict = "holds"
        else:
            verdict = "FAILS"
        fa = f"{aa:.3f}" if aa is not None else "  -  "
        fr = f"{ar:.3f}" if ar is not None else "  -  "
        fo = f"{ov:.3f}" if ov is not None else "  -  "
        print(f"{CLASS_NAMES[band]:<10}{s['acceptance_rate']:>8.3f}"
              f"{fa:>10}{fr:>10}{fo:>10}   {verdict}")

    print()
    alpha_g, beta_g, cm_g = build_guarded_abstraction(df, tau)
    print("Guarded abstraction alpha_guarded (accepted inputs only):")
    print(pd.DataFrame(alpha_g, index=CLASS_NAMES, columns=CLASS_NAMES)
          .round(4).to_string())
    print()

    summary = {
        "threshold": tau,
        "acceptance_rate": beta,
        "guarded_confusion_matrix": cm_g.tolist(),
        "alpha_guarded": np.round(alpha_g, 6).tolist(),
        "per_band_statistics": stats,
        "threshold_sweep": threshold_sweep(df).to_dict(orient="records"),
    }
    with open(RESULTS / "guard.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {RESULTS / 'guard.json'}")
    print("\nNext: python -m src.guarded_analysis  (risk with vs without guard)")


if __name__ == "__main__":
    main()
