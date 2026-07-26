"""Stage 8b (adapted): run PRISM and check agreement with exact.py.

This is the agreement gate. exact.py computes P(premature EOL within the
horizon) by numpy matrix-power; PRISM computes the same property by
reachability model checking on the generated health-chain DTMC. The two are
independent solvers of the same model. If they agree to a tight tolerance
for every initial band, that is strong evidence the closed-loop analysis is
arithmetically correct - the multi-method agreement the TaxiNet study relies
on.

PRISM is invoked once per initial band, passing the band as the INIT
constant. Requires a Java runtime and PRISM 4.x; set PRISM_LIB if PRISM is
not at the default location.

    python -m src.run_prism
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import re
import subprocess
from pathlib import Path

from src.config import PROJECT_ROOT, RESULTS
from src.exact import (
    HEALTH_STATES,
    HORIZON,
    N_BANDS,
    build_transition_matrix,
    failure_probability,
    load_alpha,
)

DEFAULT_PRISM_LIB = r"C:\prism-4.10.1\lib"
PRISM_LIB = os.environ.get("PRISM_LIB", DEFAULT_PRISM_LIB)

PRISM_DIR = PROJECT_ROOT / "prism"
TOLERANCE = 1e-4        # agreement tolerance between PRISM and exact


def prism_command(model: Path, props: Path, init_band: int,
                  explicit: bool = False) -> list[str]:
    """PRISM invocation for one initial band, passed as the INIT constant."""
    classpath = str(Path(PRISM_LIB) / "*")
    command = [
        "java",
        f"-Djava.library.path={PRISM_LIB}",
        "-cp", classpath,
        "prism.PrismCL",
        str(model), str(props),
        "-const", f"INIT={init_band}",
    ]
    if explicit:
        command.append("-explicit")
    return command


def run_prism_for_band(model: Path, props: Path, init_band: int) -> float:
    """Invoke PRISM for one initial band and return the single result."""
    for explicit in (False, True):
        command = prism_command(model, props, init_band, explicit=explicit)
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=300,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "java not found on the path. PRISM requires a Java runtime."
            ) from exc

        output = completed.stdout + completed.stderr
        if "UnsatisfiedLinkError" in output and not explicit:
            continue
        if "Error" in output or completed.returncode != 0:
            raise RuntimeError(
                f"PRISM failed.\ncommand: {' '.join(command)}\n\n{output}"
            )
        return parse_single_result(completed.stdout)

    raise RuntimeError(
        "PRISM could not load its native library and the explicit engine "
        f"also failed. Check prism.dll in {PRISM_LIB}."
    )


def parse_single_result(output: str) -> float:
    """Extract the single 'Result:' value from PRISM's output."""
    for line in output.splitlines():
        m = re.match(r"Result:\s*([0-9.eE+-]+)", line.strip())
        if m:
            return float(m.group(1))
    raise RuntimeError(
        f"no Result parsed from PRISM output:\n\n{output[:2000]}"
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    model = PRISM_DIR / "health_chain.prism"
    props = PRISM_DIR / "health_chain.props"

    if not Path(PRISM_LIB).exists():
        print(f"PRISM library directory not found: {PRISM_LIB}")
        print(r'Set it, e.g.  $env:PRISM_LIB = "C:\prism-4.10.1\lib"')
        return
    if not model.exists():
        print(f"{model} not found. Run  python -m src.prism_model  first.")
        return

    # exact.py reference values
    alpha = load_alpha()
    P = build_transition_matrix(alpha)

    print(f"Agreement gate: PRISM vs exact.py, horizon N = {HORIZON}\n")
    header = f"{'start band':<12}{'exact':>12}{'PRISM':>12}{'|diff|':>12}   status"
    print(header)
    print("-" * len(header))

    all_agree = True
    comparison = {}
    for band in range(N_BANDS):
        exact_p = failure_probability(P, band)["p_premature_eol"]
        prism_p = run_prism_for_band(model, props, band)
        diff = abs(exact_p - prism_p)
        agree = diff < TOLERANCE
        all_agree = all_agree and agree
        status = "agree" if agree else "DISAGREE"
        print(f"{HEALTH_STATES[band]:<12}{exact_p:>12.6f}{prism_p:>12.6f}"
              f"{diff:>12.2e}   {status}")
        comparison[HEALTH_STATES[band]] = {
            "exact": round(exact_p, 8),
            "prism": round(prism_p, 8),
            "abs_diff": diff,
            "agree": bool(agree),
        }

    print()
    if all_agree:
        print(f"All start bands agree to within {TOLERANCE:.0e}. Two")
        print("independent solvers - numpy matrix-power and PRISM model")
        print("checking - converge on the same closed-loop failure")
        print("probability, so the result is not an artefact of one method.")
    else:
        print("DISAGREEMENT. The two methods differ beyond tolerance - the")
        print("model definitions have diverged and must be reconciled before")
        print("the numbers can be trusted.")

    with open(RESULTS / "prism_comparison.json", "w") as f:
        json.dump({
            "horizon": HORIZON,
            "tolerance": TOLERANCE,
            "all_agree": all_agree,
            "by_initial_band": comparison,
        }, f, indent=2)
    print(f"\nWrote {RESULTS / 'prism_comparison.json'}")


if __name__ == "__main__":
    main()
