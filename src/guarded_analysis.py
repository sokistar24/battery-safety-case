"""Stage 11 (adapted): closed-loop risk with versus without the guard.

The guarded control cycle:
  - each cycle the guard accepts the classifier's SoH estimate with
    probability beta (confidence above threshold), or rejects it with
    probability 1 - beta and applies a conservative FAIL-SAFE
  - the fail-safe is the deterministic fallback of the presentation: when
    the AI is not trusted, apply a gentle default charge/discharge policy
    that never over-stresses the cell. It cannot cause optimistic over-
    stress, so under fail-safe the cell only ages at the baseline rate.
  - when accepted, fade is driven by the conditional abstraction
    alpha_guarded (built from confident inputs only)

So the guarded fade probability for a true band h is

    beta * fade_from(alpha_guarded, h)  +  (1 - beta) * BASE_FADE

This is the direct closed-loop analogue of the paper's guarded model: the
guard trades perception risk for reliance on a fail-safe. The question is
whether it lowers system risk (P premature EOL) - and, given the Stage 9
finding that the guard's premise FAILS for DEGRADED, whether an overall
improvement hides a per-band regression.

    python -m src.guarded_analysis
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np

from src.config import RESULTS
from src.exact import (
    BASE_FADE,
    DEAD,
    HEALTH_STATES,
    HORIZON,
    N_BANDS,
    N_STATES,
    build_transition_matrix,
    failure_probability,
    fade_probability,
    load_alpha,
    validate_transition_matrix,
)
from src.guard import DEFAULT_THRESHOLD, build_guarded_abstraction, load_predictions
from src.model import CLASS_NAMES


def guarded_expected_fade(alpha_guarded: np.ndarray, beta: float,
                          h: int) -> float:
    """Guarded fade probability for true band h.

    With probability beta the (confident) classifier estimate drives control,
    with fade averaged over alpha_guarded[h]. With probability 1 - beta the
    fail-safe applies, which never over-stresses, so fade is baseline only.
    """
    accepted_fade = sum(alpha_guarded[h, est] * fade_probability(h, est)
                        for est in range(N_BANDS))
    failsafe_fade = BASE_FADE
    return beta * accepted_fade + (1 - beta) * failsafe_fade


def build_guarded_transition_matrix(alpha_guarded: np.ndarray,
                                    beta: float) -> np.ndarray:
    """Health-chain transition matrix under the guard."""
    P = np.zeros((N_STATES, N_STATES))
    for h in range(N_BANDS):
        p_fade = guarded_expected_fade(alpha_guarded, beta, h)
        P[h, h + 1] = p_fade
        P[h, h] += 1.0 - p_fade
    P[DEAD, DEAD] = 1.0
    validate_transition_matrix(P)
    return P


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    alpha = load_alpha()
    P_unguarded = build_transition_matrix(alpha)

    try:
        df = load_predictions()
    except FileNotFoundError as exc:
        print(f"{exc}\nRun src.evaluate first.")
        return

    tau = DEFAULT_THRESHOLD
    alpha_g, beta, _ = build_guarded_abstraction(df, tau)
    P_guarded = build_guarded_transition_matrix(alpha_g, beta)

    print(f"Closed-loop risk with vs without the guard "
          f"(tau={tau}, beta={beta:.3f}, horizon N={HORIZON})\n")

    header = (f"{'start band':<10}{'unguarded':>12}{'guarded':>12}"
              f"{'change':>12}")
    print(header)
    print("-" * len(header))

    comparison = {}
    for h in range(N_BANDS):
        u = failure_probability(P_unguarded, h)["p_premature_eol"]
        g = failure_probability(P_guarded, h)["p_premature_eol"]
        change = g - u
        arrow = "lower" if change < -1e-6 else ("higher" if change > 1e-6 else "same")
        print(f"{HEALTH_STATES[h]:<10}{u:>12.4f}{g:>12.4f}{change:>+12.4f}"
              f"  {arrow}")
        comparison[HEALTH_STATES[h]] = {
            "unguarded": round(u, 6),
            "guarded": round(g, 6),
            "change": round(change, 6),
        }

    print()
    # The headline: does the guard help the fleet-representative HEALTHY start?
    h_change = comparison["HEALTHY"]["change"]
    if h_change < -1e-4:
        print(f"The guard LOWERS risk from a HEALTHY start "
              f"({comparison['HEALTHY']['unguarded']:.4f} -> "
              f"{comparison['HEALTHY']['guarded']:.4f}).")
    elif h_change > 1e-4:
        print(f"The guard RAISES risk from a HEALTHY start - the fail-safe "
              f"reliance does not pay off here.")
    else:
        print("The guard leaves HEALTHY-start risk essentially unchanged.")

    print()
    print("Caveat from Stage 9: the guard's confidence premise FAILS for the")
    print("DEGRADED band. Any overall risk reduction comes from the bands")
    print("where the premise holds (HEALTHY, NEAR_EOL), not from the guard")
    print("working uniformly. A headline risk number hides that the middle")
    print("band's abstraction was degraded, not improved, by the guard.")

    with open(RESULTS / "guarded_analysis.json", "w") as f:
        json.dump({
            "threshold": tau,
            "beta": beta,
            "horizon": HORIZON,
            "alpha_guarded": np.round(alpha_g, 6).tolist(),
            "by_initial_band": comparison,
            "failsafe_model": (
                "On rejection the fail-safe applies a gentle default policy "
                "that never over-stresses; fade is baseline only. Guarded "
                "fade = beta * alpha_guarded-driven fade + (1-beta) * baseline."
            ),
            "caveat": (
                "The guard's premise fails for DEGRADED (Stage 9); overall "
                "risk change aggregates a real improvement on HEALTHY/NEAR_EOL "
                "with a degraded middle-band abstraction."
            ),
        }, f, indent=2)
    print(f"\nWrote {RESULTS / 'guarded_analysis.json'}")


if __name__ == "__main__":
    main()
