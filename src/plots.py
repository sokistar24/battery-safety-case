"""Generate the key figures for the report and presentation.

Each figure carries one message and maps to a presentation point:

  fig1_capacity_fade      real degradation data and the SoH bands
  fig2_confusion          the perception error, split into optimistic
                          (safety) vs pessimistic (availability)
  fig3_risk_intervals     P(premature EOL) by horizon with confidence
                          intervals; the verified safety claim
  fig4_guard_premise      the guard's per-band premise - and its DEGRADED
                          failure
  fig5_thermal_drift      the headline: under real 43 degC drift, accuracy
                          collapses while confidence rises

Run after the pipeline has produced its results:

    python -m src.plots
"""

from __future__ import annotations

import json

import numpy as np

from src.config import DATA_PROCESSED, FIGURES, RESULTS

# A restrained, consistent palette.
C_HEALTHY = "#2ca02c"
C_DEGRADED = "#ff7f0e"
C_NEAR_EOL = "#d62728"
C_PRIMARY = "#1f77b4"
C_ACCENT = "#9467bd"
BAND_COLOURS = [C_HEALTHY, C_DEGRADED, C_NEAR_EOL]
BAND_NAMES = ["HEALTHY", "DEGRADED", "NEAR_EOL"]


def _load(name):
    path = RESULTS / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
    })
    FIGURES.mkdir(parents=True, exist_ok=True)
    return plt


def fig1_capacity_fade(plt):
    """Real capacity fade across the four G1 cells, with SoH band bands."""
    import pandas as pd
    from src.config import RATED_CAPACITY, SOH_HEALTHY, SOH_DEGRADED

    csv = DATA_PROCESSED / "battery_cycles.csv"
    if not csv.exists():
        print("  skip fig1: battery_cycles.csv not found")
        return
    df = pd.read_csv(csv)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cell, sub in df.groupby("cell"):
        sub = sub.sort_values("cycle_index")
        ax.plot(range(len(sub)), sub["capacity"], linewidth=1.3, alpha=0.8,
                label=cell)
    ax.axhline(RATED_CAPACITY * SOH_HEALTHY, color=C_HEALTHY, ls="--", lw=1)
    ax.axhline(RATED_CAPACITY * SOH_DEGRADED, color=C_NEAR_EOL, ls="--", lw=1)
    ax.text(0.01, RATED_CAPACITY * SOH_HEALTHY + 0.01, "HEALTHY >= 1.80 Ah",
            color=C_HEALTHY, fontsize=9, transform=ax.get_yaxis_transform())
    ax.text(0.01, RATED_CAPACITY * SOH_DEGRADED + 0.01, "NEAR_EOL < 1.60 Ah",
            color=C_NEAR_EOL, fontsize=9, transform=ax.get_yaxis_transform())
    ax.set_xlabel("discharge cycle")
    ax.set_ylabel("capacity (Ah)")
    ax.set_title("Real capacity fade (NASA G1 cells) and SoH bands")
    ax.legend(fontsize=9, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_capacity_fade.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig1_capacity_fade.png")


def fig2_confusion(plt):
    """Confusion matrix heatmap with optimistic/pessimistic annotation."""
    ab = _load("abstraction.json")
    if not ab:
        print("  skip fig2: abstraction.json not found")
        return
    cm = np.array(ab["provenance"]["confusion_matrix"])
    dec = ab.get("error_decomposition", {})

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.3),
                                  gridspec_kw={"width_ratios": [1.15, 1]})

    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), BAND_NAMES, rotation=20, ha="right")
    ax.set_yticks(range(3), BAND_NAMES)
    ax.set_xlabel("predicted band")
    ax.set_ylabel("true band")
    ax.set_title("Confusion matrix (real test set)")
    for i in range(3):
        for j in range(3):
            colour = "white" if cm[i, j] > cm.max() * 0.5 else "black"
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color=colour, fontsize=12)
    # outline optimistic (upper triangle) vs pessimistic (lower)
    for i in range(3):
        for j in range(3):
            if j < i:      # optimistic (predicted healthier)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                             fill=False, edgecolor=C_NEAR_EOL, lw=2.5))
            elif j > i:    # pessimistic
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                             fill=False, edgecolor=C_PRIMARY, lw=1.5, ls=":"))

    # bar: optimistic vs pessimistic error mass
    opt = dec.get("optimistic_errors", 0)
    pes = dec.get("pessimistic_errors", 0)
    ax2.bar(["optimistic\n(safety hazard)", "pessimistic\n(availability)"],
            [opt, pes], color=[C_NEAR_EOL, C_PRIMARY])
    ax2.set_ylabel("error count")
    ax2.set_title("Error mass by safety direction")
    for i, v in enumerate([opt, pes]):
        ax2.text(i, v + 0.2, str(v), ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_confusion.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig2_confusion.png")


def fig3_risk_intervals(plt):
    """P(premature EOL) vs horizon, with bootstrap CIs and PRISM agreement."""
    exact = _load("exact_analysis.json")
    boot = _load("bootstrap.json")
    if not exact:
        print("  skip fig3: exact_analysis.json not found")
        return

    fbh = exact.get("failure_by_horizon", {})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band, colour in zip(BAND_NAMES, BAND_COLOURS):
        if band in fbh:
            series = fbh[band]
            ax.plot(range(len(series)), series, color=colour, lw=1.8,
                    label=band)
    # mark the horizon and its CI for HEALTHY
    if boot:
        h = boot["by_initial_band"].get("HEALTHY", {})
        horizon = exact["degradation_model"]["horizon"]
        if h:
            ax.errorbar([horizon], [h["point_estimate"]],
                        yerr=[[h["point_estimate"] - h["ci_lower"]],
                              [h["ci_upper"] - h["point_estimate"]]],
                        fmt="o", color=C_HEALTHY, capsize=4, markersize=6,
                        label="HEALTHY 95% CI at N")
    ax.set_xlabel("horizon N (cycles)")
    ax.set_ylabel("P(premature EOL within N)")
    ax.set_title("Verified closed-loop risk, with confidence interval")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_risk_intervals.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig3_risk_intervals.png")


def fig4_guard_premise(plt):
    """Per-band accepted vs rejected accuracy - the guard's premise check."""
    guard = _load("guard.json")
    if not guard:
        print("  skip fig4: guard.json not found")
        return
    stats = guard["per_band_statistics"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3)
    w = 0.35
    acc = [stats[b].get("accuracy_accepted") or 0 for b in BAND_NAMES]
    rej = [stats[b].get("accuracy_rejected") or 0 for b in BAND_NAMES]
    ax.bar(x - w / 2, acc, w, label="accepted (confident)", color=C_PRIMARY)
    ax.bar(x + w / 2, rej, w, label="rejected (unsure)", color="#bbbbbb")
    ax.set_xticks(x, BAND_NAMES)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Guard premise: are confident predictions more accurate?")
    ax.legend(fontsize=9)
    # annotate the failing band
    for i, b in enumerate(BAND_NAMES):
        a = stats[b].get("accuracy_accepted")
        r = stats[b].get("accuracy_rejected")
        if a is not None and r is not None and a < r:
            ax.annotate("premise FAILS\n(confident = wrong)",
                        xy=(i, max(a, r) + 0.05), ha="center", fontsize=9,
                        color=C_NEAR_EOL, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_guard_premise.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig4_guard_premise.png")


def fig5_thermal_drift(plt):
    """The headline: accuracy down, confidence up under real thermal drift."""
    shift = _load("distribution_shift.json")
    if not shift:
        print("  skip fig5: distribution_shift.json not found")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = ["nominal\n(24 degC, G1)", f"shifted\n({shift['shift_ambient_C']} degC)"]
    acc = [shift["accuracy_nominal"], shift["accuracy_shifted"]]
    conf = [shift["confidence_nominal"], shift["confidence_shifted"]]
    x = np.arange(2)
    w = 0.35
    ax.bar(x - w / 2, acc, w, label="accuracy", color=C_PRIMARY)
    ax.bar(x + w / 2, conf, w, label="mean confidence", color=C_ACCENT)
    ax.axhline(1 / 3, color="gray", ls=":", lw=1)
    ax.text(1.35, 1 / 3 + 0.01, "chance", color="gray", fontsize=8)
    ax.set_xticks(x, groups)
    ax.set_ylabel("value")
    ax.set_ylim(0, 1.05)
    ax.set_title("Under real thermal drift: accuracy collapses, "
                 "confidence rises")
    ax.legend(fontsize=9)
    # the arrows telling the story
    ax.annotate("", xy=(0.825, shift["accuracy_shifted"]),
                xytext=(-0.175, shift["accuracy_nominal"]),
                arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=1.5,
                                connectionstyle="arc3,rad=-0.2"))
    ax.annotate("", xy=(1.175, shift["confidence_shifted"]),
                xytext=(0.175, shift["confidence_nominal"]),
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=1.5,
                                connectionstyle="arc3,rad=0.2"))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_thermal_drift.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig5_thermal_drift.png")


def main():
    plt = _setup()
    print("Generating figures:")
    fig1_capacity_fade(plt)
    fig2_confusion(plt)
    fig3_risk_intervals(plt)
    fig4_guard_premise(plt)
    fig5_thermal_drift(plt)
    print(f"\nFigures written to {FIGURES}")


if __name__ == "__main__":
    main()
