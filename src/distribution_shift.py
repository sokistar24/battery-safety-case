"""Stage 14 (adapted): distribution shift under REAL thermal drift.

The tinysafe prototype simulated drift by injecting synthetic noise. Real
NASA data lets us do something far stronger: test the frozen classifier
against a cell aged under genuinely different operating conditions.

The model was trained on the four G1 cells (24 degC, 2A discharge). Here it
is evaluated, WITHOUT retraining, on B0031 - a G3 cell aged at 43 degC. This
is a real operational distribution shift: high-temperature aging changes the
discharge-curve shape the classifier keys on. It is exactly the situation the
presentation's continuous-monitoring argument targets - the field conditions
differ from the validation lab.

Honest scope. B0031's capacity spans only ~1.83 -> 1.67 Ah, so under the
shared absolute SoH banding it occupies HEALTHY and DEGRADED but never
reaches NEAR_EOL. The shift therefore concentrates on the middle band -
which is precisely where Stage 9 showed the model is weakest and the guard's
premise fails. The test asks: under real thermal drift, does the safety
envelope still hold, and would the runtime monitor even notice?

The banding uses the SAME absolute capacity thresholds as G1, so "DEGRADED"
denotes the same physical capacity range across cells - a stated modelling
choice that makes the comparison meaningful.

    python -m src.distribution_shift
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np
import pandas as pd

from src.abstraction import build_abstraction
from src.config import (
    DATA_RAW,
    FEATURES,
    NOISE_SEED,
    RESULTS,
    SENSOR_NOISE_SD,
)
from src.exact import (
    HEALTH_STATES,
    HORIZON,
    N_BANDS,
    build_transition_matrix,
    failure_probability,
)
from src.guard import DEFAULT_THRESHOLD
from src.model import CLASS_NAMES
from src.nasa_loader import (
    apply_sensor_noise,
    extract_features,
    load_discharge_cycles,
    soh_band,
)

SHIFT_CELL = "B0031.mat"          # G3, 43 degC
SHIFT_AMBIENT = 43


def build_shift_dataset(mat_path):
    """Feature dataset for the shift cell, same features + noise as training.

    The noise seed is offset so the shift cell's noise draw is independent of
    the training data's, while remaining reproducible.
    """
    rows = []
    for record in load_discharge_cycles(mat_path):
        feats = extract_features(record)
        band = soh_band(record["capacity"])
        feats["battery_class"] = band
        feats["battery_state"] = {"HEALTHY": 0, "DEGRADED": 1,
                                  "NEAR_EOL": 2}[band]
        feats["capacity"] = record["capacity"]
        feats["ambient"] = record["ambient"]
        rows.append(feats)
    df = pd.DataFrame(rows)
    df = apply_sensor_noise(df, SENSOR_NOISE_SD, NOISE_SEED + 1)
    return df


def run_frozen_model(df: pd.DataFrame):
    """Run the frozen G1-trained classifier on the shift data."""
    import pickle
    import torch
    from src.config import MODELS
    from src.model import BatteryClassifier

    model = BatteryClassifier()
    model.load_state_dict(torch.load(MODELS / "battery_classifier.pt"))
    model.eval()
    with open(MODELS / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    X = df[list(FEATURES)].to_numpy(dtype=np.float32)
    Xs = torch.tensor(scaler.transform(X), dtype=torch.float32)
    probs = model.predict_proba(Xs).numpy()
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    y = df["battery_state"].to_numpy()
    return y, preds, conf


def confusion(y, preds) -> np.ndarray:
    cm = np.zeros((N_BANDS, N_BANDS), dtype=int)
    np.add.at(cm, (y, preds), 1)
    return cm


def load_nominal_metrics() -> dict:
    """The nominal (G1 test) metrics for comparison."""
    with open(RESULTS / "metrics.json") as f:
        m = json.load(f)
    boot = None
    boot_path = RESULTS / "bootstrap.json"
    if boot_path.exists():
        with open(boot_path) as f:
            boot = json.load(f)
    return {"metrics": m, "bootstrap": boot}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    mat_path = DATA_RAW / SHIFT_CELL
    if not mat_path.exists():
        print(f"{mat_path} not found. Copy the 43 degC cell {SHIFT_CELL} "
              "into data/raw/ first.")
        return

    df = build_shift_dataset(mat_path)
    print(f"Real thermal distribution shift: G1 (24degC) -> {SHIFT_CELL} "
          f"({SHIFT_AMBIENT}degC)\n")
    print(f"Shift cell: {len(df)} discharge cycles, bands present: "
          f"{sorted(df['battery_class'].unique())}")
    print(f"Capacity range: [{df['capacity'].min():.3f}, "
          f"{df['capacity'].max():.3f}] Ah\n")

    try:
        y, preds, conf = run_frozen_model(df)
    except (ImportError, FileNotFoundError) as exc:
        print(f"Cannot run frozen model: {exc}\nRun src.train first.")
        return

    # --- accuracy and confidence under shift ----------------------------
    acc_shift = float((preds == y).mean())
    conf_shift = float(conf.mean())

    nominal = load_nominal_metrics()
    acc_nom = nominal["metrics"].get("accuracy")
    conf_nom = nominal["metrics"].get("mean_max_confidence")

    print("                     nominal (G1)   shifted (43degC)")
    print(f"  accuracy          {acc_nom:>12}   {acc_shift:>15.3f}")
    if conf_nom is not None:
        print(f"  mean confidence   {conf_nom:>12}   {conf_shift:>15.3f}")
    print()

    # --- the drift-detection question -----------------------------------
    beta_shift = float((conf >= DEFAULT_THRESHOLD).mean())
    print(f"Guard acceptance rate on shifted data: beta = {beta_shift:.3f}")
    if conf_nom is not None and conf_shift >= conf_nom - 0.02:
        print("  Confidence did NOT fall under shift. The model is about as")
        print("  confident on 43degC cells as on 24degC ones, so the guard's")
        print("  acceptance rate would not flag the drift - the monitor is")
        print("  blind to a shift that degrades accuracy. (Stage 14 tinysafe")
        print("  finding, reproduced on real thermal drift.)")
    else:
        print("  Confidence fell under shift, so a confidence monitor would")
        print("  see some signal - though whether it falls ENOUGH to trip a")
        print("  threshold is the operational question.")
    print()

    # --- shifted confusion, alpha, and risk vs envelope -----------------
    cm = confusion(y, preds)
    print("Shifted confusion matrix (rows=true, cols=pred):")
    present_bands = [b for b in range(N_BANDS) if cm[b].sum() > 0]
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
    print()

    risk_note = None
    if len(present_bands) == N_BANDS:
        alpha_shift = build_abstraction(cm)
        P = build_transition_matrix(alpha_shift)
        r = failure_probability(P, 0)["p_premature_eol"]
        print(f"Closed-loop risk under shift (HEALTHY start): {r:.4f}")
        boot = nominal.get("bootstrap")
        if boot:
            ci = boot["by_initial_band"]["HEALTHY"]
            lo, hi = ci["ci_lower"], ci["ci_upper"]
            inside = lo <= r <= hi
            print(f"  validated envelope (95% CI): [{lo:.4f}, {hi:.4f}]")
            print(f"  --> risk is {'INSIDE' if inside else 'OUTSIDE'} the "
                  f"validated envelope")
            risk_note = {"risk_shift": r, "envelope": [lo, hi],
                         "inside": bool(inside)}
    else:
        missing = [CLASS_NAMES[b] for b in range(N_BANDS)
                   if b not in present_bands]
        print(f"Shift cell has no true samples for band(s) {missing}, so a "
              f"full 3-band shifted alpha cannot be built. Reporting the "
              f"per-band accuracy on the bands present instead:")
        for b in present_bands:
            mask = y == b
            band_acc = float((preds[mask] == y[mask]).mean())
            print(f"    {CLASS_NAMES[b]:<10}: n={int(mask.sum()):>3}, "
                  f"frozen-model accuracy {band_acc:.3f}")

    summary = {
        "shift_cell": SHIFT_CELL,
        "shift_ambient_C": SHIFT_AMBIENT,
        "n_cycles": int(len(df)),
        "bands_present": [CLASS_NAMES[b] for b in present_bands],
        "accuracy_nominal": acc_nom,
        "accuracy_shifted": round(acc_shift, 4),
        "confidence_nominal": conf_nom,
        "confidence_shifted": round(conf_shift, 4),
        "guard_acceptance_shifted": round(beta_shift, 4),
        "confusion_matrix_shifted": cm.tolist(),
        "risk_vs_envelope": risk_note,
        "interpretation": (
            "Real thermal shift (24->43 degC) on the frozen G1 model. The "
            "shift concentrates on the DEGRADED band, where the model is "
            "weakest. Whether confidence falls determines if a runtime "
            "monitor could detect the drift."
        ),
    }
    with open(RESULTS / "distribution_shift.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {RESULTS / 'distribution_shift.json'}")


if __name__ == "__main__":
    main()
