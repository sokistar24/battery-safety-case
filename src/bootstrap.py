"""Stage 13 (adapted): bootstrap confidence intervals on P(premature EOL).

The closed-loop failure probability is estimated from a finite test set, so
it carries sampling uncertainty. This module quantifies that uncertainty by
resampling:

    repeat B times:
        resample the test set with replacement (stratified by true band)
        rebuild the confusion matrix from the resample
        rebuild alpha and the closed-loop chain, recompute P(premature EOL)
    report the 2.5th and 97.5th percentiles of the B results

This is the pragmatic stand-in for the paper's FACT method. FACT gives a
formally-guaranteed (1 - delta) coverage interval; the bootstrap gives an
asymptotic approximation. It makes the same methodological point - a safety
probability estimated from finite data must be reported as an interval, not
a point - without FACT's integration overhead. For a real assurance case
FACT (or an equivalent with a coverage guarantee) would replace it; given
this model's small state space, that is a natural upgrade.

With only ~96 test samples the intervals are wide, which is itself the
finding: a safety claim from one operating condition's worth of data is
weakly resolved, and the interval shrinks only as sqrt(n).

    python -m src.bootstrap
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np
import pandas as pd

from src.abstraction import build_abstraction
from src.config import RESULTS
from src.exact import (
    HEALTH_STATES,
    HORIZON,
    N_BANDS,
    build_transition_matrix,
    failure_probability,
)
from src.model import CLASS_NAMES

DEFAULT_B = 2000        # bootstrap resamples
CONFIDENCE = 0.95


def load_test_labels(path=None) -> pd.DataFrame:
    path = path or (RESULTS / "test_predictions.csv")
    df = pd.read_csv(path)
    required = {"true_state", "predicted_state"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"test_predictions.csv missing columns: {missing}")
    return df


def confusion_from_labels(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((N_BANDS, N_BANDS), dtype=int)
    np.add.at(cm, (true, pred), 1)
    return cm


def _risk_from_labels(true, pred, initial_band, horizon) -> float:
    """Confusion matrix -> alpha -> closed-loop P(premature EOL), one number."""
    cm = confusion_from_labels(true, pred)
    if (cm.sum(axis=1) == 0).any():
        return np.nan          # a band absent from the resample; guarded below
    alpha = build_abstraction(cm)
    P = build_transition_matrix(alpha)
    return failure_probability(P, initial_band, horizon)["p_premature_eol"]


def bootstrap_risk(labels: pd.DataFrame, initial_band: int,
                   horizon: int = HORIZON, n_resamples: int = DEFAULT_B,
                   seed: int = 13) -> dict:
    """Bootstrap distribution of P(premature EOL) from one initial band.

    Resampling is stratified by true band, so each resample has the same
    per-band counts as the test set - matching the stratified split and
    keeping every resample's alpha well-defined (an unstratified resample
    could omit a rare band and leave a row of alpha undefined).
    """
    rng = np.random.default_rng(seed)

    by_band = {
        code: labels.loc[labels["true_state"] == code,
                         "predicted_state"].to_numpy()
        for code in range(N_BANDS)
    }

    point = _risk_from_labels(
        labels["true_state"].to_numpy(),
        labels["predicted_state"].to_numpy(),
        initial_band, horizon,
    )

    samples = np.empty(n_resamples)
    for b in range(n_resamples):
        true_parts, pred_parts = [], []
        for code, preds in by_band.items():
            if len(preds) == 0:
                continue
            idx = rng.integers(0, len(preds), size=len(preds))
            pred_parts.append(preds[idx])
            true_parts.append(np.full(len(preds), code))
        samples[b] = _risk_from_labels(
            np.concatenate(true_parts),
            np.concatenate(pred_parts),
            initial_band, horizon,
        )

    lo = float(np.percentile(samples, 100 * (1 - CONFIDENCE) / 2))
    hi = float(np.percentile(samples, 100 * (1 + CONFIDENCE) / 2))

    return {
        "initial_band": HEALTH_STATES[initial_band],
        "point_estimate": float(point),
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_median": float(np.median(samples)),
        "ci_lower": lo,
        "ci_upper": hi,
        "ci_width": hi - lo,
        "relative_width": (hi - lo) / point if point > 0 else float("inf"),
        "std_error": float(samples.std(ddof=1)),
        "n_resamples": n_resamples,
        "confidence": CONFIDENCE,
        "samples": samples,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        labels = load_test_labels()
    except FileNotFoundError as exc:
        print(f"{exc}\nRun  python -m src.evaluate  first.")
        return

    print(f"Bootstrap confidence intervals for P(premature EOL within "
          f"N={HORIZON})")
    print(f"{DEFAULT_B} stratified resamples, {int(CONFIDENCE * 100)}% "
          f"percentile intervals\n")

    header = (f"{'start':<10} {'point':>9} {'95% CI':>22} "
              f"{'width':>9} {'rel width':>10}")
    print(header)
    print("-" * len(header))

    results = {}
    for band in range(N_BANDS):
        r = bootstrap_risk(labels, band)
        results[HEALTH_STATES[band]] = {k: v for k, v in r.items()
                                        if k != "samples"}
        ci = f"[{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"
        rel = (f"{r['relative_width']:.0%}"
               if np.isfinite(r["relative_width"]) else "inf")
        print(f"{HEALTH_STATES[band]:<10} {r['point_estimate']:>9.4f} "
              f"{ci:>22} {r['ci_width']:>9.4f} {rel:>10}")

    print()
    print("The intervals are wide because the test set is small "
          f"({len(labels)} samples).")
    print("This is the honest cost of one operating condition's data: the")
    print("safety probability is weakly resolved, and the interval narrows")
    print("only as sqrt(n). More matched cells would tighten it; FACT would")
    print("replace the approximation with a guaranteed-coverage bound.")

    with open(RESULTS / "bootstrap.json", "w") as f:
        json.dump({
            "horizon": HORIZON,
            "n_resamples": DEFAULT_B,
            "confidence": CONFIDENCE,
            "n_test_samples": int(len(labels)),
            "by_initial_band": results,
        }, f, indent=2)
    print(f"\nWrote {RESULTS / 'bootstrap.json'}")


if __name__ == "__main__":
    main()
