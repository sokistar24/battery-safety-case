"""Stage 5 (ported): the probabilistic abstraction alpha for SoH.

Row-normalises the held-out confusion matrix into

    alpha(s, s_est) = P(classifier predicts band s_est | true band is s)

exactly as in the tinysafe prototype and the TaxiNet paper. The only change
from the synthetic version is interpretive: the three states are State-of-
Health bands (HEALTHY, DEGRADED, NEAR_EOL), and the safety-relevant
decomposition of the error mass is different.

For a battery-health manager the errors split into two physically distinct
kinds:

  OPTIMISTIC error - the classifier predicts a HEALTHIER band than the truth
    (upper triangle of alpha). The manager then applies charge/discharge
    rates suited to a healthier cell, over-stressing an aged one. This is
    the safety hazard.

  PESSIMISTIC error - the classifier predicts a WORSE band than the truth
    (lower triangle). The manager treats a good cell as aged and derates it.
    Safe, but wasteful: it retires usable capacity early and costs service
    availability.

This asymmetry is the whole point of the SoH framing and it is what the
closed-loop model downstream turns into risk (optimistic) versus lost
availability (pessimistic). The abstraction records both so the split is
visible before the closed loop is even built.

    python -m src.abstraction
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import RESULTS
from src.model import CLASS_NAMES   # ("HEALTHY", "DEGRADED", "NEAR_EOL")

# Band codes: 0 = HEALTHY (best), 2 = NEAR_EOL (worst). A predicted code
# LOWER than the true code means "predicted healthier than truth" = optimistic.
N_BANDS = len(CLASS_NAMES)


def load_confusion_matrix(path=None) -> np.ndarray:
    path = path or (RESULTS / "confusion_matrix.csv")
    df = pd.read_csv(path, index_col=0)
    cm = df.to_numpy()
    validate_confusion_matrix(cm)
    return cm


def validate_confusion_matrix(cm: np.ndarray) -> None:
    assert cm.ndim == 2, "confusion matrix must be 2-dimensional"
    assert cm.shape[0] == cm.shape[1], f"not square: {cm.shape}"
    assert cm.shape[0] == N_BANDS, f"expected {N_BANDS} bands, got {cm.shape[0]}"
    assert (cm >= 0).all(), "negative counts in confusion matrix"
    empty = np.where(cm.sum(axis=1) == 0)[0]
    if len(empty):
        names = [CLASS_NAMES[i] for i in empty]
        raise ValueError(
            f"no test observations for true band(s) {names}. alpha cannot be "
            "estimated for a band that was never observed."
        )


def build_abstraction(cm: np.ndarray) -> np.ndarray:
    """Row-normalise a confusion matrix into the abstraction alpha."""
    validate_confusion_matrix(cm)
    alpha = cm / cm.sum(axis=1, keepdims=True)
    validate_abstraction(alpha)
    return alpha


def validate_abstraction(alpha: np.ndarray) -> None:
    assert (alpha >= 0).all(), "negative probability in alpha"
    assert (alpha <= 1).all(), "probability greater than one in alpha"
    row_sums = alpha.sum(axis=1)
    bad = np.where(np.abs(row_sums - 1.0) > 1e-6)[0]
    if len(bad):
        raise AssertionError(
            f"rows {bad.tolist()} do not sum to 1 "
            f"(sums: {row_sums[bad].round(9).tolist()})"
        )


def _round_preserving_sum(row: np.ndarray, decimals: int) -> np.ndarray:
    """Round a probability vector so it still sums to exactly 1 (for PRISM)."""
    rounded = np.round(row, decimals)
    residual = round(1.0 - rounded.sum(), decimals + 2)
    if abs(residual) > 0:
        rounded[int(np.argmax(rounded))] += residual
    return np.round(rounded, decimals + 2)


def to_prism(alpha: np.ndarray, variable: str = "soh",
             estimate: str = "soh_est", decimals: int = 6) -> str:
    """Render alpha as PRISM DTMC commands, one per true band."""
    lines = []
    for i in range(N_BANDS):
        probs = _round_preserving_sum(alpha[i], decimals)
        terms = [
            f"{p:.{decimals}f}: ({estimate}'={j})"
            for j, p in enumerate(probs) if p > 0.0
        ]
        joined = "\n           + ".join(terms)
        lines.append(
            f"    // true band {CLASS_NAMES[i]}\n"
            f"    [] {variable}={i} -> {joined};"
        )
    return "\n".join(lines)


def error_decomposition(cm: np.ndarray) -> dict:
    """Split error mass into optimistic (over-stress hazard) and pessimistic
    (wasteful but safe), using the band ordering.

    Optimistic: predicted band < true band (healthier than reality) -> upper
    triangle. Pessimistic: predicted band > true band -> lower triangle.
    """
    n = int(cm.sum())
    correct = int(np.trace(cm))

    optimistic = 0
    pessimistic = 0
    for true_i in range(N_BANDS):
        for pred_j in range(N_BANDS):
            if pred_j < true_i:
                optimistic += int(cm[true_i, pred_j])   # predicted healthier
            elif pred_j > true_i:
                pessimistic += int(cm[true_i, pred_j])   # predicted worse

    # The single most dangerous cell: truly NEAR_EOL, predicted HEALTHY.
    worst_optimistic = int(cm[N_BANDS - 1, 0])

    return {
        "total_observations": n,
        "correct": correct,
        "overall_accuracy": round(correct / n, 4),
        "optimistic_errors": optimistic,
        "pessimistic_errors": pessimistic,
        "optimistic_fraction": round(optimistic / n, 4),
        "pessimistic_fraction": round(pessimistic / n, 4),
        "worst_case_NEAR_EOL_as_HEALTHY": worst_optimistic,
    }


def summarise(alpha: np.ndarray, cm: np.ndarray) -> dict:
    decomp = error_decomposition(cm)
    return {
        "description": (
            "Probabilistic abstraction alpha(s, s_est) = "
            "P(estimated SoH band | true SoH band), from the held-out "
            "confusion matrix."
        ),
        "band_order": list(CLASS_NAMES),
        "band_codes": list(range(N_BANDS)),
        "alpha": {
            CLASS_NAMES[i]: {
                CLASS_NAMES[j]: round(float(alpha[i, j]), 6)
                for j in range(N_BANDS)
            } for i in range(N_BANDS)
        },
        "alpha_matrix": np.round(alpha, 6).tolist(),
        "provenance": {
            "confusion_matrix": cm.tolist(),
            "observations_per_true_band": cm.sum(axis=1).tolist(),
            "total_observations": int(cm.sum()),
        },
        "error_decomposition": decomp,
        "safety_interpretation": (
            "Optimistic errors (predicting a healthier band than truth) are "
            "the safety hazard: the manager over-stresses an aged cell. "
            "Pessimistic errors are safe but waste capacity. The closed-loop "
            "model turns the optimistic mass into physical risk and the "
            "pessimistic mass into lost availability."
        ),
        "assumptions": [
            "The four pooled G1 cells share operating conditions (24 degC, "
            "2A discharge), so their confusion matrices may be combined.",
            "The test set is representative of the G1 operational condition; "
            "other conditions (temperature, load) are treated as distribution "
            "shift, not covered by this abstraction.",
            "A sensor-noise model is applied to the features; the noise level "
            "is a stated deployment-realism assumption.",
            "Probabilities are point estimates from a finite sample and carry "
            "sampling uncertainty (quantified by the bootstrap stage).",
        ],
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    cm = load_confusion_matrix()
    alpha = build_abstraction(cm)
    summary = summarise(alpha, cm)

    with open(RESULTS / "abstraction.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(RESULTS / "abstraction_prism.txt", "w") as f:
        f.write("// Stage 5: SoH perception abstraction, generated by "
                "src/abstraction.py\n// Regenerate after retraining.\n\n")
        f.write(to_prism(alpha) + "\n")

    print("Abstraction alpha  (rows = true band, cols = estimated band)")
    print(pd.DataFrame(alpha, index=CLASS_NAMES, columns=CLASS_NAMES)
          .round(4).to_string())
    print(f"\nRow sums: {alpha.sum(axis=1).round(12).tolist()}\n")

    d = summary["error_decomposition"]
    print(f"Overall accuracy      : {d['overall_accuracy']:.3f}")
    print(f"Optimistic errors     : {d['optimistic_errors']} "
          f"({d['optimistic_fraction']:.1%})  <- SAFETY HAZARD "
          f"(over-stress aged cell)")
    print(f"Pessimistic errors    : {d['pessimistic_errors']} "
          f"({d['pessimistic_fraction']:.1%})  <- wasteful but safe "
          f"(derate good cell)")
    print(f"Worst cell (NEAR_EOL read as HEALTHY): "
          f"{d['worst_case_NEAR_EOL_as_HEALTHY']} case(s)")
    print()
    print(f"Wrote {RESULTS / 'abstraction.json'}")
    print(f"Wrote {RESULTS / 'abstraction_prism.txt'}")


if __name__ == "__main__":
    main()
