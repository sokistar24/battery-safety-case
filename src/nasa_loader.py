"""Stage 2: real NASA battery data loader.

This replaces the synthetic sensor generator of the tinysafe prototype. The
audit (Stage 1) confirmed that B0005's discharge cycles give a workable
three-band State-of-Health classification problem at ~78% accuracy. This
module turns those cycles into the same per-sample CSV schema the rest of
the pipeline already consumes, so nothing downstream changes:

    sample_id, <feature columns>, battery_state, battery_class, capacity, soh

where battery_state is 0=HEALTHY, 1=DEGRADED, 2=NEAR_EOL - the SoH bands
replacing the synthetic LOW/NORMAL/HIGH, with the same integer coding so the
model, abstraction, DTMC and PRISM code need no change.

The sample unit is one DISCHARGE cycle. Features are summary statistics of
that cycle's voltage / current / temperature curves; the label is the SoH
band derived from the cycle's measured capacity. The classifier must infer
health from the shape of the discharge curve WITHOUT being given the
capacity - which is the real perception task an on-board battery manager
faces.

    python -m src.nasa_loader
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.config import (
    BAND_NAMES,
    DATA_RAW,
    FEATURES,
    NOISE_SEED,
    RATED_CAPACITY,
    SENSOR_NOISE_SD,
    SOH_DEGRADED,
    SOH_HEALTHY,
)

# Integer coding for the SoH bands. Kept as 0/1/2 so every downstream module
# - which was written for LOW/NORMAL/HIGH = 0/1/2 - works unchanged.
BAND_TO_CODE = {"HEALTHY": 0, "DEGRADED": 1, "NEAR_EOL": 2}


def load_discharge_cycles(mat_path, cell_name: str | None = None) -> list[dict]:
    """Parse one NASA .mat into a list of discharge-cycle records.

    Only discharge cycles carry a Capacity scalar - our SoH ground truth -
    so charge and impedance cycles are skipped. The access path was
    validated against the real B0005.mat in Stage 1.
    """
    mat = loadmat(str(mat_path))
    if cell_name is None:
        from pathlib import Path
        cell_name = Path(mat_path).stem

    cycles = mat[cell_name]["cycle"][0, 0]
    n = cycles.shape[1]

    records = []
    for i in range(n):
        if cycles["type"][0, i][0] != "discharge":
            continue
        data = cycles["data"][0, i][0, 0]
        if "Capacity" not in data.dtype.names:
            continue
        try:
            capacity = float(data["Capacity"][0, 0])
        except (IndexError, ValueError):
            continue
        if not np.isfinite(capacity) or capacity <= 0:
            continue

        records.append({
            "cell": cell_name,
            "cycle_index": i,
            "capacity": capacity,
            "voltage": np.asarray(data["Voltage_measured"]).ravel(),
            "current": np.asarray(data["Current_measured"]).ravel(),
            "temperature": np.asarray(data["Temperature_measured"]).ravel(),
            "ambient": float(cycles["ambient_temperature"][0, i][0, 0]),
        })
    return records


def extract_features(record: dict) -> dict:
    """Summary features of one discharge cycle. Must match config.FEATURES.

    These are deliberately simple and physically interpretable. The
    classifier sees only these, never the capacity.
    """
    v = record["voltage"]
    t = record["temperature"]
    i = record["current"]

    features = {
        "volt_mean": float(np.mean(v)),
        "volt_min": float(np.min(v)),
        "volt_std": float(np.std(v)),
        "discharge_duration": int(np.sum(v > 3.6)),   # proxy: healthy holds longer
        "temp_max": float(np.max(t)),
        "temp_rise": float(np.max(t) - np.min(t)),
        "curr_mean": float(np.mean(i)),
    }
    # Ensure we produce exactly the configured feature set, in order.
    return {k: features[k] for k in FEATURES}


def soh_band(capacity: float, rated: float = RATED_CAPACITY) -> str:
    soh = capacity / rated
    if soh >= SOH_HEALTHY:
        return "HEALTHY"
    if soh >= SOH_DEGRADED:
        return "DEGRADED"
    return "NEAR_EOL"


def apply_sensor_noise(df: pd.DataFrame, noise_sd: float,
                       seed: int) -> pd.DataFrame:
    """Add Gaussian sensor noise to the feature columns only.

    Noise is scaled per-feature by that feature's standard deviation, so
    noise_sd is in interpretable units ("one sd of sensor noise"). The label,
    capacity and provenance columns are untouched: the classifier misreads a
    noisy signal, but the ground-truth health band is unchanged. This is the
    perception-error model - error enters through sensing, not labelling.
    """
    if noise_sd <= 0:
        return df
    rng = np.random.default_rng(seed)
    noised = df.copy()
    for feature in FEATURES:
        sd = df[feature].std()
        noised[feature] = df[feature] + rng.normal(0, noise_sd * sd, len(df))
    return noised


def build_dataset(mat_paths, noise_sd: float | None = None,
                  noise_seed: int | None = None) -> pd.DataFrame:
    """Build the per-cycle dataset from one or more cell files.

    If noise_sd is None, the values in config are used. Pass noise_sd=0 to
    build a clean (noise-free) dataset, e.g. for comparison.
    """
    if noise_sd is None:
        noise_sd = SENSOR_NOISE_SD
    if noise_seed is None:
        noise_seed = NOISE_SEED

    if isinstance(mat_paths, (str, bytes)) or hasattr(mat_paths, "suffix"):
        mat_paths = [mat_paths]

    rows = []
    for path in mat_paths:
        for record in load_discharge_cycles(path):
            feats = extract_features(record)
            band = soh_band(record["capacity"])
            feats["battery_class"] = band
            feats["battery_state"] = BAND_TO_CODE[band]
            feats["capacity"] = record["capacity"]
            feats["soh"] = record["capacity"] / RATED_CAPACITY
            feats["cell"] = record["cell"]
            feats["cycle_index"] = record["cycle_index"]
            rows.append(feats)

    df = pd.DataFrame(rows)
    df = df.sort_values(["cell", "cycle_index"]).reset_index(drop=True)

    # Apply the sensor-noise model to the features before assigning ids.
    df = apply_sensor_noise(df, noise_sd, noise_seed)

    df.insert(0, "sample_id", np.arange(len(df)))
    return df


def check_dataset(df: pd.DataFrame) -> dict:
    """Data-quality checks, mirroring the synthetic generator's gate."""
    assert not df[list(FEATURES)].isnull().values.any(), "missing feature values"
    assert df["sample_id"].is_unique, "duplicate sample_id"

    present = set(df["battery_class"].unique())
    assert present.issubset(set(BAND_NAMES)), f"unexpected bands: {present}"
    assert len(present) >= 2, f"need >=2 bands, found {present}"

    counts = df["battery_class"].value_counts()
    return {
        "n_samples": int(len(df)),
        "n_cells": int(df["cell"].nunique()),
        "band_counts": counts.to_dict(),
        "capacity_range": [round(float(df["capacity"].min()), 4),
                           round(float(df["capacity"].max()), 4)],
        "feature_means": df[list(FEATURES)].mean().round(3).to_dict(),
    }


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    # The four G1 cells: matched experimental conditions (24 degC ambient,
    # 2A constant-current discharge), so they can be pooled. Cells aged under
    # different temperatures or loads would introduce a covariate shift and
    # are held out for the distribution-shift experiment instead.
    g1_cells = ["B0005.mat", "B0006.mat", "B0007.mat", "B0018.mat"]
    mat_paths = [DATA_RAW / n for n in g1_cells if (DATA_RAW / n).exists()]

    if not mat_paths:
        print(f"No G1 cell files found in {DATA_RAW}. "
              "Place at least B0005.mat there first.")
        return

    print(f"Cells found: {[p.name for p in mat_paths]}\n")
    df = build_dataset(mat_paths)
    summary = check_dataset(df)

    out_path = DATA_RAW.parent / "processed" / "battery_cycles.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Built {summary['n_samples']} discharge-cycle samples "
          f"from {summary['n_cells']} cell(s)")
    print(f"Sensor noise   : sd = {SENSOR_NOISE_SD} (per-feature units, "
          f"seed {NOISE_SEED})")
    print(f"Capacity range : {summary['capacity_range']} Ah")
    print(f"Band counts    : {summary['band_counts']}")
    print(f"Feature means  : {summary['feature_means']}")
    print(f"\nWrote {out_path}")
    print("\nThis CSV has the same schema the pipeline expects. Next:")
    print("  python -m src.train")


if __name__ == "__main__":
    main()
