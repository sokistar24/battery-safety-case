"""Stage 1: data audit for the NASA PCoE battery dataset.

Before porting any of the assurance pipeline to real data, we answer three
go/no-go questions. Each is cheap and each can kill the project early,
which is the point: it is far better to learn now than after a week of
porting.

    Q1  Can we extract clean per-cycle features from the raw .mat file?
        (Does the parsing work, and is the data physically sensible?)

    Q2  Does capacity fade give usable State-of-Health (SoH) bands with a
        reasonable class balance?
        (If 95% of cycles fall in one band, there is nothing to classify.)

    Q3  Are the bands non-trivially separable - overlapping enough that a
        classifier makes real errors, but structured enough that it does
        better than chance?
        (If the features perfectly predict SoH, the closed-loop risk is
        zero and the assurance analysis is vacuous. If they carry no
        signal, there is no useful classifier. We need the middle.)

Only if all three pass do we proceed to port the pipeline. The audit reads
ONE cell (B0005) - enough to make the call.

    python -m src.audit

Design decisions this audit assumes, to be confirmed by its output:
  - the sample unit is one DISCHARGE cycle (charge/impedance ignored)
  - the label is an SoH band derived from that cycle's Capacity
  - features are summary statistics of the cycle's V / I / T curves
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
FIGURES = PROJECT_ROOT / "results" / "figures"

# SoH band thresholds, as fraction of rated capacity. NASA's end-of-life is
# 30% fade (70% remaining). We split the operating range into three bands.
# These are initial guesses; the audit reports whether they give a usable
# class balance and we tune them if not.
RATED_CAPACITY = 2.0        # Ah, nominal for these 18650 cells
SOH_HEALTHY = 0.90          # >= 90% of rated -> HEALTHY
SOH_DEGRADED = 0.80         # 80-90% -> DEGRADED; < 80% -> NEAR_EOL

BAND_NAMES = ("HEALTHY", "DEGRADED", "NEAR_EOL")


def load_cell(mat_path: Path, cell_name: str | None = None) -> list[dict]:
    """Parse one NASA .mat file into a list of discharge-cycle records.

    Each record holds the cycle's raw V/I/T arrays and its capacity scalar.
    Charge and impedance cycles are skipped - only discharge cycles carry a
    Capacity measurement, which is our SoH ground truth.
    """
    mat = loadmat(str(mat_path))
    if cell_name is None:
        cell_name = mat_path.stem      # 'B0005'
    cycles = mat[cell_name]["cycle"][0, 0]
    n = cycles.shape[1]

    records = []
    for i in range(n):
        ctype = cycles["type"][0, i][0]
        if ctype != "discharge":
            continue
        data = cycles["data"][0, i][0, 0]
        # Capacity is present only on discharge cycles; guard anyway.
        if "Capacity" not in data.dtype.names:
            continue
        try:
            capacity = float(data["Capacity"][0, 0])
        except (IndexError, ValueError):
            continue
        if not np.isfinite(capacity) or capacity <= 0:
            continue

        records.append({
            "cycle_index": i,
            "capacity": capacity,
            "voltage": np.asarray(data["Voltage_measured"]).ravel(),
            "current": np.asarray(data["Current_measured"]).ravel(),
            "temperature": np.asarray(data["Temperature_measured"]).ravel(),
            "ambient": float(cycles["ambient_temperature"][0, i][0, 0]),
        })
    return records


def extract_features(record: dict) -> dict:
    """Summary features of one discharge cycle's curves.

    The classifier will see these, NOT the capacity. The question the audit
    answers is whether the shape of the discharge curve carries enough
    signal to infer the health band without being told the capacity.
    """
    v = record["voltage"]
    t = record["temperature"]
    i = record["current"]

    return {
        "volt_mean": float(np.mean(v)),
        "volt_min": float(np.min(v)),
        "volt_std": float(np.std(v)),
        # Discharge duration proxy: a healthy cell holds voltage longer, so
        # the number of measurements above a mid threshold shrinks with age.
        "n_above_3v6": int(np.sum(v > 3.6)),
        "temp_max": float(np.max(t)),
        "temp_mean": float(np.mean(t)),
        "temp_rise": float(np.max(t) - np.min(t)),
        "curr_mean": float(np.mean(i)),
        "n_measurements": int(len(v)),
    }


def soh_band(capacity: float, rated: float = RATED_CAPACITY) -> str:
    """Map a capacity to a State-of-Health band."""
    soh = capacity / rated
    if soh >= SOH_HEALTHY:
        return "HEALTHY"
    if soh >= SOH_DEGRADED:
        return "DEGRADED"
    return "NEAR_EOL"


def audit(mat_path: Path) -> dict:
    """Run the three go/no-go checks on one cell."""
    import pandas as pd

    records = load_cell(mat_path)

    rows = []
    for r in records:
        feats = extract_features(r)
        feats["capacity"] = r["capacity"]
        feats["soh"] = r["capacity"] / RATED_CAPACITY
        feats["band"] = soh_band(r["capacity"])
        feats["cycle_index"] = r["cycle_index"]
        rows.append(feats)
    df = pd.DataFrame(rows)

    # --- Q1: parsing and physical sanity --------------------------------
    q1 = {
        "n_discharge_cycles": len(df),
        "capacity_first": round(float(df["capacity"].iloc[0]), 4),
        "capacity_last": round(float(df["capacity"].iloc[-1]), 4),
        "capacity_monotonic_fade": bool(
            df["capacity"].iloc[-1] < df["capacity"].iloc[0]
        ),
        "voltage_in_range": bool(
            df["volt_min"].min() > 2.0 and df["volt_mean"].max() < 4.3
        ),
        "temp_in_range": bool(
            df["temp_max"].max() < 60 and df["temp_mean"].min() > 10
        ),
    }
    q1["pass"] = bool(
        q1["n_discharge_cycles"] > 50
        and q1["capacity_monotonic_fade"]
        and q1["voltage_in_range"]
        and q1["temp_in_range"]
    )

    # --- Q2: class balance ----------------------------------------------
    counts = df["band"].value_counts().reindex(BAND_NAMES).fillna(0).astype(int)
    present = int((counts > 0).sum())
    balance = (counts.min() / counts.max()) if counts.max() > 0 else 0.0
    q2 = {
        "band_counts": counts.to_dict(),
        "bands_present": present,
        "balance_ratio": round(float(balance), 3),
        # We need at least two bands with real representation. Three is
        # ideal; two is workable. One band means no classification problem.
        "pass": bool(present >= 2 and counts[counts > 0].min() >= 10),
    }

    # --- Q3: separability (the Goldilocks check) ------------------------
    q3 = _separability_check(df)

    return {
        "cell": mat_path.stem,
        "dataframe": df,
        "q1_parsing": q1,
        "q2_balance": q2,
        "q3_separability": q3,
        "verdict": bool(q1["pass"] and q2["pass"] and q3["pass"]),
    }


def _separability_check(df) -> dict:
    """Fit a quick classifier on the features and check accuracy is in the
    useful middle band - well above chance, well below perfect."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    feature_cols = [
        "volt_mean", "volt_min", "volt_std", "n_above_3v6",
        "temp_max", "temp_mean", "temp_rise", "curr_mean",
    ]
    X = df[feature_cols].to_numpy()
    y = df["band"].to_numpy()

    n_classes = len(np.unique(y))
    if n_classes < 2:
        return {"pass": False, "reason": "only one band present",
                "cv_accuracy": None}

    chance = 1.0 / n_classes
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # Small folds because some bands may be small.
    try:
        scores = cross_val_score(clf, X, y, cv=3)
        acc = float(scores.mean())
    except ValueError:
        return {"pass": False, "reason": "too few samples per band for CV",
                "cv_accuracy": None}

    # Useful middle: clearly beats chance, but not near-perfect (which would
    # make closed-loop risk vacuous). The exact upper bound is a judgement;
    # we flag rather than fail a very high value.
    beats_chance = acc > chance + 0.15
    not_trivial = acc < 0.98
    return {
        "n_classes": n_classes,
        "chance_level": round(chance, 3),
        "cv_accuracy": round(acc, 3),
        "beats_chance": bool(beats_chance),
        "not_trivially_separable": bool(not_trivial),
        "pass": bool(beats_chance),   # low separability is the real killer
        "note": (
            "very high accuracy - bands may be too separable; consider "
            "finer bands so the classifier makes more errors"
            if not not_trivial else "accuracy in a useful range"
        ),
    }


def plot_audit(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = result["dataframe"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # capacity fade with band thresholds
    ax = axes[0]
    ax.plot(df["cycle_index"], df["capacity"], color="#1f77b4", linewidth=1.5)
    ax.axhline(RATED_CAPACITY * SOH_HEALTHY, color="#2ca02c", ls="--",
               label=f"HEALTHY >= {SOH_HEALTHY:.0%}")
    ax.axhline(RATED_CAPACITY * SOH_DEGRADED, color="#d62728", ls="--",
               label=f"NEAR_EOL < {SOH_DEGRADED:.0%}")
    ax.set_xlabel("cycle index")
    ax.set_ylabel("capacity (Ah)")
    ax.set_title(f"{result['cell']}: capacity fade and SoH bands")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # band counts
    ax = axes[1]
    counts = df["band"].value_counts().reindex(BAND_NAMES).fillna(0)
    colours = ["#2ca02c", "#ff7f0e", "#d62728"]
    ax.bar(range(len(BAND_NAMES)), counts.values, color=colours)
    ax.set_xticks(range(len(BAND_NAMES)), BAND_NAMES)
    ax.set_ylabel("discharge cycles")
    ax.set_title("Class balance across SoH bands")
    ax.grid(axis="y", alpha=0.3)

    # feature separability: voltage feature vs capacity, coloured by band
    ax = axes[2]
    band_colour = {"HEALTHY": "#2ca02c", "DEGRADED": "#ff7f0e",
                   "NEAR_EOL": "#d62728"}
    for band in BAND_NAMES:
        sub = df[df["band"] == band]
        if len(sub):
            ax.scatter(sub["n_above_3v6"], sub["temp_max"],
                       s=15, alpha=0.5, color=band_colour[band], label=band)
    ax.set_xlabel("measurements above 3.6V (discharge duration proxy)")
    ax.set_ylabel("max temperature (degC)")
    ax.set_title("Feature separability by band")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = FIGURES / "stage1_audit.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Wrote {out}")


def main() -> None:
    mat_path = RAW / "B0005.mat"
    if not mat_path.exists():
        print(f"{mat_path} not found. Place B0005.mat in data/raw/ first.")
        return

    print(f"Auditing {mat_path.name}\n")
    result = audit(mat_path)

    q1 = result["q1_parsing"]
    print("Q1  Parsing and physical sanity")
    print(f"    discharge cycles found : {q1['n_discharge_cycles']}")
    print(f"    capacity fade          : {q1['capacity_first']} -> "
          f"{q1['capacity_last']} Ah "
          f"({'monotonic' if q1['capacity_monotonic_fade'] else 'NOT fading'})")
    print(f"    voltage in range       : {q1['voltage_in_range']}")
    print(f"    temperature in range   : {q1['temp_in_range']}")
    print(f"    --> {'PASS' if q1['pass'] else 'FAIL'}\n")

    q2 = result["q2_balance"]
    print("Q2  SoH band class balance")
    print(f"    band counts            : {q2['band_counts']}")
    print(f"    bands present          : {q2['bands_present']} of 3")
    print(f"    balance ratio          : {q2['balance_ratio']} "
          f"(min/max band count)")
    print(f"    --> {'PASS' if q2['pass'] else 'FAIL'}\n")

    q3 = result["q3_separability"]
    print("Q3  Separability (the Goldilocks check)")
    if q3.get("cv_accuracy") is not None:
        print(f"    classes                : {q3['n_classes']}")
        print(f"    chance level           : {q3['chance_level']}")
        print(f"    3-fold CV accuracy     : {q3['cv_accuracy']}")
        print(f"    beats chance           : {q3['beats_chance']}")
        print(f"    not trivially separable: {q3['not_trivially_separable']}")
        print(f"    note                   : {q3['note']}")
    else:
        print(f"    could not assess       : {q3.get('reason')}")
    print(f"    --> {'PASS' if q3['pass'] else 'FAIL'}\n")

    print("=" * 55)
    if result["verdict"]:
        print("VERDICT: GO. Real NASA data gives a workable classification")
        print("problem. Proceed to port the pipeline (Stage 2).")
    else:
        print("VERDICT: NOT YET. One or more checks failed above. We adjust")
        print("band thresholds, features, or add cells before porting -")
        print("cheaper to fix now than after the pipeline is ported.")
    print("=" * 55)

    plot_audit(result)


if __name__ == "__main__":
    main()
