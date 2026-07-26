"""Stage 7 (adapted): exact closed-loop analysis of the SoH manager.

This is the battery analogue of the TaxiNet closed loop. There, the airplane
position evolves under control actions driven by perception, and "unsafe" is
reaching the taxiway edge within a horizon. Here the cell's true health
evolves under charge/discharge actions driven by SoH perception, and
"unsafe" is reaching premature end-of-life (DEAD) within a horizon of N
cycles.

Why a dynamic (not static) model. The TaxiNet paper models a genuinely
dynamic loop - the state moves each step and errors accumulate, so the
safety property is a reachability P=?[F(error)]. We match that structure:
health degrades cycle by cycle, and optimistic misclassification
ACCELERATES the degradation, so repeated over-stress can drive the cell to
premature EOL. A single mis-estimate is not catastrophic; the hazard is
cumulative, exactly as a single TaxiNet mis-perception is not catastrophic
but accumulated drift leaves the taxiway.

The closed loop, per cycle:
  1. true health band  h in {HEALTHY, DEGRADED, NEAR_EOL}
  2. classifier estimates h_est ~ alpha(h, .)        (perception error)
  3. controller applies the charge/discharge rate rated safe for h_est
  4. if h_est is OPTIMISTIC (healthier than h), the rate over-stresses the
     cell and its effective age advances faster this cycle
  5. health transitions downward accordingly; DEAD is absorbing

Degradation rule (a simple, stated first-order model - the paper likewise
uses "a simple discrete model" of dynamics):
  - baseline: each cycle the cell advances toward the next-worse band with
    probability BASE_FADE (slow natural aging)
  - over-stress: an optimistic estimate adds EXTRA_FADE_PER_BAND per band of
    optimism to that probability (accelerated aging)
  - a cell in NEAR_EOL that is over-stressed can transition to DEAD

These rates are assumptions, isolated here so they can be varied and
defended. The abstraction alpha is measured from real data; the degradation
rule is the modelled physics that turns perception error into risk.

    python -m src.exact
"""

from __future__ import annotations

import json

import numpy as np

from src.config import RESULTS
from src.model import CLASS_NAMES        # HEALTHY, DEGRADED, NEAR_EOL

# --- chain states ----------------------------------------------------------
# True-health chain: the three SoH bands plus an absorbing DEAD state that
# represents premature end-of-life (the unsafe outcome).
HEALTH_STATES = ("HEALTHY", "DEGRADED", "NEAR_EOL", "DEAD")
DEAD = 3
N_STATES = len(HEALTH_STATES)
N_BANDS = 3                              # HEALTHY/DEGRADED/NEAR_EOL

# --- degradation model (stated assumptions) --------------------------------
# Baseline probability that a cell advances one health band in a cycle from
# natural aging alone (no over-stress). Small: aging is gradual.
BASE_FADE = 0.05
# Additional advance probability per band of optimistic misclassification.
# An estimate one band too healthy adds this; two bands adds twice.
EXTRA_FADE_PER_BAND = 0.25

HORIZON = 20        # cycles; short, like the paper's between-waypoint horizon


def load_alpha(path=None) -> np.ndarray:
    path = path or (RESULTS / "abstraction.json")
    with open(path) as f:
        data = json.load(f)
    return np.array(data["alpha_matrix"], dtype=float)


def controller_rate_band(h_est: int) -> int:
    """The controller applies the charge/discharge rate rated safe for the
    ESTIMATED health band. We identify that rate simply by the band index:
    band 0 = most aggressive (safe only for HEALTHY), band 2 = gentlest.
    """
    return h_est


def optimism(true_h: int, est_h: int) -> int:
    """Bands of optimism: how much healthier the estimate is than the truth.
    Positive = optimistic (dangerous), 0 or negative = safe.
    Health codes increase with degradation, so estimating a LOWER code than
    truth means 'estimated healthier' = optimistic.
    """
    return max(0, true_h - est_h)


def fade_probability(true_h: int, est_h: int) -> float:
    """Probability the cell advances one health band this cycle, given true
    health and the (possibly optimistic) estimate driving the control rate.
    """
    over = optimism(true_h, est_h)
    p = BASE_FADE + EXTRA_FADE_PER_BAND * over
    return min(1.0, p)


def build_transition_matrix(alpha: np.ndarray) -> np.ndarray:
    """The N_STATES x N_STATES health-chain transition matrix.

    For each true band h, we marginalise over the classifier's estimate
    (alpha[h]) to get the expected fade probability, then place mass on
    "advance one band" vs "stay". DEAD is absorbing.
    """
    P = np.zeros((N_STATES, N_STATES))

    for h in range(N_BANDS):
        # Expected fade probability, averaging over estimate distribution.
        p_fade = 0.0
        for est in range(N_BANDS):
            p_fade += alpha[h, est] * fade_probability(h, est)

        next_band = h + 1                # advance toward worse health / DEAD
        P[h, next_band] = p_fade
        P[h, h] += 1.0 - p_fade

    P[DEAD, DEAD] = 1.0                   # absorbing premature-EOL
    validate_transition_matrix(P)
    return P


def validate_transition_matrix(P: np.ndarray) -> None:
    assert P.shape == (N_STATES, N_STATES), f"bad shape {P.shape}"
    assert (P >= 0).all() and (P <= 1).all(), "probabilities out of range"
    row_sums = P.sum(axis=1)
    bad = np.where(np.abs(row_sums - 1.0) > 1e-9)[0]
    assert len(bad) == 0, f"rows {bad.tolist()} do not sum to 1"
    assert P[DEAD, DEAD] == 1.0, "DEAD must be absorbing"


def n_step_matrix(P: np.ndarray, n: int) -> np.ndarray:
    return np.linalg.matrix_power(P, n)


def failure_probability(P: np.ndarray, initial: int,
                        horizon: int = HORIZON) -> dict:
    """Exact P(reach DEAD within `horizon` cycles) from an initial band."""
    dist = n_step_matrix(P, horizon)[initial]
    return {
        "initial_state": HEALTH_STATES[initial],
        "horizon": horizon,
        "p_premature_eol": float(dist[DEAD]),
        "final_distribution": {
            HEALTH_STATES[j]: round(float(dist[j]), 6) for j in range(N_STATES)
        },
    }


def failure_by_horizon(P: np.ndarray, initial: int,
                       max_horizon: int = 40) -> list[float]:
    """P(premature EOL within n) for n = 0..max_horizon (monotone in n)."""
    probs = []
    Pn = np.eye(N_STATES)
    for _ in range(max_horizon + 1):
        probs.append(float(Pn[initial, DEAD]))
        Pn = Pn @ P
    return probs


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    alpha = load_alpha()
    P = build_transition_matrix(alpha)

    print("Health-chain transition matrix P")
    print("  rows/cols:", HEALTH_STATES)
    import pandas as pd
    print(pd.DataFrame(P, index=HEALTH_STATES, columns=HEALTH_STATES)
          .round(4).to_string())
    print()

    print("Degradation model (stated assumptions):")
    print(f"  BASE_FADE            = {BASE_FADE}  (natural aging per cycle)")
    print(f"  EXTRA_FADE_PER_BAND  = {EXTRA_FADE_PER_BAND}  "
          f"(added per band of optimistic misclassification)")
    print(f"  horizon              = {HORIZON} cycles\n")

    print(f"Exact P(premature EOL within {HORIZON} cycles) by start band:")
    results = {}
    for h in range(N_BANDS):
        r = failure_probability(P, h)
        results[HEALTH_STATES[h]] = r
        print(f"  start {HEALTH_STATES[h]:<9}: {r['p_premature_eol']:.6f}")
    print()

    # A cell starting HEALTHY is the headline: how often does the AI-driven
    # loop drive a fresh cell to premature death within the horizon?
    headline = results["HEALTHY"]["p_premature_eol"]
    print(f"Headline: a HEALTHY cell reaches premature EOL within {HORIZON} "
          f"cycles\n         with probability {headline:.4f} under this "
          f"perception model.\n")

    summary = {
        "description": (
            "Exact finite-horizon probability of premature end-of-life for "
            "the closed-loop SoH manager, from the health-chain DTMC whose "
            "transition probabilities combine the measured perception "
            "abstraction alpha with a stated degradation model."
        ),
        "health_states": list(HEALTH_STATES),
        "degradation_model": {
            "base_fade": BASE_FADE,
            "extra_fade_per_band": EXTRA_FADE_PER_BAND,
            "horizon": HORIZON,
            "note": (
                "base_fade and extra_fade_per_band are modelling assumptions, "
                "not measured. alpha is measured from real data. Optimistic "
                "misclassification accelerates fade; pessimistic does not."
            ),
        },
        "transition_matrix": np.round(P, 6).tolist(),
        "finite_horizon": {
            HEALTH_STATES[h]: results[HEALTH_STATES[h]] for h in range(N_BANDS)
        },
        "failure_by_horizon": {
            HEALTH_STATES[h]: failure_by_horizon(P, h) for h in range(N_BANDS)
        },
    }
    with open(RESULTS / "exact_analysis.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {RESULTS / 'exact_analysis.json'}")


if __name__ == "__main__":
    main()
