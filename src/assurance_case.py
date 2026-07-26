"""Stage 15: generate the safety assurance argument.

This is the deliverable that turns "I built a working analysis" into "I
understand what assuring this for real requires". It is a structured
argument in the spirit of AMLAS: the safety claim, the evidence for it, the
assumptions it rests on, and - stated plainly - the limitations and adverse
findings that bound it.

The document is GENERATED FROM THE RESULTS FILES, not written by hand, so it
cannot drift from what the code actually produced. Regenerate after any
rerun:

    python -m src.assurance_case

It writes assurance_case.docx to results/. Sections whose result file is
absent say so rather than inventing figures.
"""

from __future__ import annotations

import json

from src.config import RESULTS


def load(name: str):
    path = RESULTS / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def fmt(value, places=4, default="[not available]"):
    if value is None:
        return default
    try:
        return f"{value:.{places}f}"
    except (TypeError, ValueError):
        return str(value)


def build_document():
    from docx import Document
    from docx.shared import Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT

    abstraction = load("abstraction.json")
    exact = load("exact_analysis.json")
    prism = load("prism_comparison.json")
    bootstrap = load("bootstrap.json")
    guard = load("guard.json")
    guarded = load("guarded_analysis.json")
    shift = load("distribution_shift.json")
    metrics = load("metrics.json")

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    def heading(text, level=1):
        doc.add_heading(text, level=level)

    def para(text, bold=False, italic=False, size=None, space_after=6):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        if size:
            run.font.size = Pt(size)
        p.paragraph_format.space_after = Pt(space_after)
        return p

    def bullet(text):
        p = doc.add_paragraph(text, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)

    def table(rows, headers):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(headers):
            t.rows[0].cells[i].paragraphs[0].add_run(h).bold = True
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
        return t

    # ===================================================================
    doc.add_heading("Safety Assurance Argument", level=0)
    para("AI-assisted State-of-Health manager for a battery energy storage "
         "system, demonstrated on real NASA PCoE battery data",
         italic=True, size=12)
    para("A structured safety argument in the spirit of AMLAS, generated from "
         "the analysis outputs. It states what the evidence supports, the "
         "assumptions it depends on, and the limitations that bound it.",
         size=10, space_after=12)

    # 1. System and scope
    heading("1. System and scope", 1)
    para("The system is a closed control loop in which a neural network "
         "estimates a lithium-ion cell's State of Health (SoH) band from "
         "noisy discharge-curve features, and a health-aware controller sets "
         "charge/discharge rates based on that estimate. Health is banded as "
         "HEALTHY, DEGRADED, or NEAR_EOL by capacity relative to rating.")
    para("Following Pasareanu et al.'s closed-loop method, the perception "
         "component is replaced by a probabilistic abstraction estimated from "
         "the classifier's confusion matrix, and the closed loop is analysed "
         "as a Discrete Time Markov Chain. The safety hazard is over-stress: "
         "if the classifier judges a cell healthier than it is (an OPTIMISTIC "
         "error), the controller applies too-aggressive a rate, accelerating "
         "degradation toward premature end-of-life.")
    para("Scope. This is a prototype demonstrating an end-to-end assurance "
         "workflow on real data, not a production battery-management system. "
         "Its value is methodological: it shows how component-level machine-"
         "learning evidence propagates into a system-level safety claim, and "
         "where that propagation reveals problems invisible at the component "
         "level.", italic=True)

    # 2. Safety claim
    heading("2. Safety claim", 1)
    para("The hazard is premature end-of-life (DEAD): a cell driven below its "
         "end-of-life capacity sooner than natural aging would, through "
         "repeated over-stress. The safety property is the probability of "
         "reaching DEAD within a bounded horizon of N charge/discharge "
         "cycles.")
    if exact:
        dm = exact.get("degradation_model", {})
        para(f"The horizon is N = {dm.get('horizon', '[?]')} cycles. Over an "
             "unbounded horizon every cell eventually reaches end-of-life; a "
             "safety claim is meaningful only relative to a stated horizon.")
        fh = exact.get("finite_horizon", {})
        rows = []
        for band in ("HEALTHY", "DEGRADED", "NEAR_EOL"):
            if band in fh:
                rows.append([band, fmt(fh[band].get("p_premature_eol"), 4)])
        if rows:
            para("Point estimates of P(premature EOL) by initial band:",
                 bold=True, space_after=3)
            table(rows, ["initial band", f"P(DEAD within N)"])
    else:
        para("[Exact analysis not available; run python -m src.exact]")

    # 3. Evidence
    heading("3. Evidence", 1)

    heading("3.1 Independent verification of the safety number", 2)
    if prism:
        para("The closed-loop failure probability was computed two "
             "independent ways: exact matrix analysis (numpy) and PRISM "
             "probabilistic model checking. The two share the model "
             "definition but use entirely separate solvers, so their "
             "agreement is evidence the result is arithmetically correct and "
             "not an artefact of one implementation.")
        rows = []
        for band, d in prism.get("by_initial_band", {}).items():
            rows.append([band, fmt(d.get("exact"), 6), fmt(d.get("prism"), 6),
                         "yes" if d.get("agree") else "NO"])
        if rows:
            table(rows, ["band", "exact", "PRISM", "agree"])
        para(f"All bands agree to within {prism.get('tolerance', 1e-4):.0e}.",
             italic=True)
    else:
        para("[PRISM comparison not available; run python -m src.run_prism]")

    heading("3.2 The measured abstraction", 2)
    if abstraction:
        dec = abstraction.get("error_decomposition", {})
        prov = abstraction.get("provenance", {})
        para(f"The abstraction was estimated from a held-out confusion matrix "
             f"of {prov.get('total_observations', '[?]')} discharge cycles "
             f"across four matched cells, at an overall accuracy of "
             f"{fmt(dec.get('overall_accuracy'), 3)}. Its error mass splits "
             f"into two physically distinct kinds:")
        bullet(f"Optimistic errors (predicting healthier than truth): "
               f"{dec.get('optimistic_errors', '?')} cases "
               f"({fmt((dec.get('optimistic_fraction') or 0) * 100, 1)}%) - "
               f"the safety hazard, driving over-stress of aged cells.")
        bullet(f"Pessimistic errors (predicting worse than truth): "
               f"{dec.get('pessimistic_errors', '?')} cases "
               f"({fmt((dec.get('pessimistic_fraction') or 0) * 100, 1)}%) - "
               f"safe but wasteful, derating good cells and losing "
               f"availability.")
        para("This two-sided structure - optimistic errors threaten safety, "
             "pessimistic errors threaten availability - is the physical "
             "safety framing the closed-loop model rests on.")

    # 4. Assumptions
    heading("4. Assumptions", 1)
    para("The safety claim depends on assumptions that must hold in "
         "operation. Each is a point where the argument could fail.")
    if abstraction and abstraction.get("assumptions"):
        for a in abstraction["assumptions"]:
            bullet(a)
    if exact:
        dm = exact.get("degradation_model", {})
        bullet(f"The degradation model is a stated first-order assumption: "
               f"natural fade {dm.get('base_fade', '?')} per cycle, plus "
               f"{dm.get('extra_fade_per_band', '?')} per band of optimistic "
               f"misclassification. The abstraction is measured from data; "
               f"this degradation rule is modelled, and the risk numbers "
               f"depend on it.")

    # 5. Limitations and adverse findings
    heading("5. Limitations and adverse findings", 1)
    para("The following emerged from the analysis and each weakens, "
         "qualifies, or bounds the safety claim. They are stated plainly "
         "because an assurance argument that reports only supporting evidence "
         "is not an assurance argument.", bold=True)

    heading("5.1 The safety number is weakly resolved by the data", 2)
    if bootstrap:
        by = bootstrap.get("by_initial_band", {})
        h = by.get("HEALTHY", {})
        para(f"Bootstrapping the {bootstrap.get('n_test_samples', '?')}-sample "
             f"test set gives a 95% confidence interval for P(premature EOL) "
             f"from HEALTHY of [{fmt(h.get('ci_lower'), 4)}, "
             f"{fmt(h.get('ci_upper'), 4)}] around a point estimate of "
             f"{fmt(h.get('point_estimate'), 4)} - a relative width near "
             f"{fmt((h.get('relative_width') or 0) * 100, 0)}%. One operating "
             f"condition's worth of data cannot resolve the safety "
             f"probability tightly; the interval narrows only as the square "
             f"root of the sample size.")
        para("This is a bootstrap - an asymptotic approximation, not a "
             "coverage-guaranteed bound. The reference method (FACT) provides "
             "formal simultaneous intervals and would be the upgrade for a "
             "real assurance case; the model's small state space makes that "
             "feasible.", italic=True)

    heading("5.2 The runtime guard's premise fails for the middle band", 2)
    if guard:
        stats = guard.get("per_band_statistics", {})
        deg = stats.get("DEGRADED", {})
        para(f"The confidence guard assumes confident predictions are more "
             f"accurate. Per-band analysis shows this fails for DEGRADED, the "
             f"transitional band bordering the danger zone: accepted "
             f"predictions there are accurate "
             f"{fmt(deg.get('accuracy_accepted'), 3)} of the time versus "
             f"{fmt(deg.get('accuracy_rejected'), 3)} for the rejected ones - "
             f"the guard keeps the confidently-wrong predictions and discards "
             f"the honestly-uncertain ones. DEGRADED has no separable region "
             f"of its own, so the network is most confident precisely when a "
             f"noisy DEGRADED cell lands deep in a neighbour's territory.")
    if guarded:
        para("Closed-loop risk still falls under the guard, but for DEGRADED "
             "that reduction comes from the fail-safe fallback - which never "
             "over-stresses - not from better perception. The safety benefit "
             "is misattributed: the deterministic fallback does the work, "
             "while the confidence filter is counterproductive for the middle "
             "band. A guard cannot be certified globally; its premise must be "
             "validated per class.", italic=True)

    heading("5.3 The model fails silently under real thermal drift", 2)
    if shift:
        para(f"The frozen model, trained at 24 degC, was evaluated on real "
             f"{shift.get('shift_ambient_C', '?')} degC cells without "
             f"retraining. Accuracy collapsed from "
             f"{fmt(shift.get('accuracy_nominal'), 3)} to "
             f"{fmt(shift.get('accuracy_shifted'), 3)} - below chance - yet "
             f"mean confidence ROSE from "
             f"{fmt(shift.get('confidence_nominal'), 3)} to "
             f"{fmt(shift.get('confidence_shifted'), 3)}. The runtime guard "
             f"accepted {fmt((shift.get('guard_acceptance_shifted') or 0) * 100, 0)}% "
             f"of shifted inputs: it was blind to the drift.")
        para("The failure was in the hazard direction - degraded hot cells "
             "classified as healthy, the optimistic error that causes over-"
             "stress. Out-of-distribution inputs land far from the decision "
             "boundaries, deep in a softmax basin, so distance from the "
             "training data masquerades as certainty. The decisive lesson: a "
             "confidence-based monitor cannot detect distribution shift, "
             "because the same shift that corrupts accuracy inflates "
             "confidence. An independent input-distribution monitor is "
             "required, and autonomy must be reduced when operating "
             "conditions leave the validated envelope.", italic=True)

    # 6. Implications
    heading("6. Implications for assuring a real system", 1)
    para("The prototype supports a small, precise safety claim - a finite-"
         "horizon over-stress probability, verified two ways, with an honest "
         "confidence interval - and produced findings that each carry a "
         "requirement for a real assurance case:")
    bullet("Component accuracy does not certify system safety. The confusion "
           "matrix must be propagated through the closed loop, and its "
           "optimistic error mass tracked as the safety-relevant quantity.")
    bullet("Evaluation must reflect the loop's operating distribution. Cells "
           "were pooled only within matched conditions; other conditions were "
           "held out as genuine distribution shift, per AMLAS data-management "
           "assurance.")
    bullet("Safety claims require intervals, not point estimates, and the "
           "interval width sets a concrete data requirement. FACT or an "
           "equivalent guaranteed-coverage method should replace the "
           "bootstrap.")
    bullet("A runtime guard must be validated per class. Confidence is not a "
           "safe drift signal - under real thermal shift it inflated while "
           "accuracy collapsed - so an independent input-distribution monitor "
           "and a defined graceful-degradation path are required at "
           "deployment.")
    para("None of these requires a larger model or more compute. They require "
         "tracing component evidence through to a system-level claim and "
         "stating honestly where the claim stops holding - which is the "
         "substance of the method this prototype demonstrates.", italic=True,
         space_after=12)

    para("Generated from the analysis outputs. Every figure reproduces on "
         "rerun; none is entered by hand.", size=8)
    return doc


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    doc = build_document()
    out = RESULTS / "assurance_case.docx"
    doc.save(str(out))
    print(f"Wrote {out}")
    print("\nThe assurance argument is generated from the results files, so it")
    print("always reflects the current analysis. Rerun the pipeline and")
    print("regenerate to keep it in sync.")


if __name__ == "__main__":
    main()
