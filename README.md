# nasasafe-battery

A closed-loop AI safety-assurance pipeline for a battery State-of-Health (SoH)
manager, demonstrated on **real NASA PCoE lithium-ion battery data**. It
reproduces and extends the method of Pasareanu et al., *Closed-Loop Analysis of
Vision-Based Autonomous Systems* (CAV 2023), replacing that paper's synthetic
aircraft-taxiing case with a real energy-system component.

A neural network estimates a cell's SoH band (HEALTHY / DEGRADED / NEAR_EOL)
from noisy discharge-curve features. A health-aware controller sets
charge/discharge rates from that estimate. If the classifier judges a cell
**healthier than it is**, the controller over-stresses it, accelerating
degradation toward premature end-of-life. The classifier's confusion matrix is
turned into a probabilistic abstraction, the closed loop is analysed as a
Discrete-Time Markov Chain, and the probability of premature end-of-life within
a bounded horizon is computed, verified, bounded with confidence intervals, and
stress-tested under real operating shifts.

## Data

NASA Prognostics Center of Excellence (PCoE) Li-ion Battery Aging dataset.

- **Training / assured system:** the four **G1 cells** (B0005, B0006, B0007,
  B0018) — all aged at 24 degC with 2 A constant-current discharge. Matched
  operating conditions, so they can legitimately be pooled.
- **Distribution-shift test:** **B0031** — a G3 cell aged at **43 degC**. Held
  out entirely and used only to test the frozen model under real thermal drift.

Only discharge cycles are used (they carry the capacity measurement that
defines the SoH label). SoH bands are set by capacity relative to the 2.0 Ah
rating: HEALTHY >= 90%, DEGRADED 80-90%, NEAR_EOL < 80%.

Place the raw `.mat` files in `data/raw/`. The G1 files are required; B0031 is
required only for the distribution-shift stage.

## Key design decisions

- **Sample unit = one discharge cycle** (not per-timestep), so samples are
  independent and the bootstrap is valid.
- **Sensor-noise model.** Classifying current SoH from a clean lab discharge
  curve is near-deterministic; the real, AI-worthy task is estimating health
  from noisy operational sensing. Gaussian noise (sd = 1.0 per-feature units)
  is added to the features as a stated deployment-realism assumption — the
  direct analogue of the camera-noise abstraction in the reference paper. The
  label comes from the true measured capacity; only the features are perturbed.
- **Safety hazard = optimistic error.** The naive HEALTHY<->NEAR_EOL confusion
  is physically implausible (fresh and dead discharge curves differ grossly),
  matching the near-zero extreme-confusion cells in the reference paper. The
  real hazard is the **one-band optimistic** error — predicting a cell
  healthier than it is — which over-stresses an aged cell. Its dual, the
  pessimistic error, is safe but wasteful (derating a good cell, losing
  availability).
- **Cumulative degradation dynamics.** Health degrades cycle by cycle;
  optimistic misclassification accelerates the fade. "Unsafe" is reaching
  premature end-of-life within N cycles — matching the reference paper's
  dynamic, reachability-based closed loop rather than a single-step risk.

## Pipeline

Run in order from the project root. Each stage writes to `results/`.

```
python -m src.audit                 # Stage 1: data go/no-go check
python -m src.nasa_loader           # build the per-cycle feature CSV (4 G1 cells)
python -m src.train                 # train the SoH classifier
python -m src.evaluate              # held-out confusion matrix
python -m src.abstraction           # confusion matrix -> alpha, error decomposition
python -m src.exact                 # closed-loop P(premature EOL), exact
python -m src.prism_model           # generate the PRISM DTMC
python -m src.run_prism             # verify: PRISM vs exact agree
python -m src.bootstrap             # confidence intervals on P(premature EOL)
python -m src.guard                 # confidence guard, per-band premise check
python -m src.guarded_analysis      # risk with vs without the guard
python -m src.distribution_shift    # frozen model under real 43 degC drift
python -m src.assurance_case        # generate the assurance argument (.docx)
python -m src.plots                 # all report/presentation figures
```

## Findings

Five findings, each about the gap between a component-level signal and
system-level safety, all on real data:

1. **The abstraction's optimistic error mass is the safety-relevant quantity**,
   distinct from raw accuracy. Optimistic errors (~11%) drive over-stress;
   pessimistic errors (~15%) only waste availability.
2. **The safety number is weakly resolved by one condition's data.** The 95%
   confidence interval on P(premature EOL) is wide; it narrows only as the
   square root of the sample size.
3. **The confidence guard's premise fails for DEGRADED**, the transitional band
   bordering the danger zone: confident predictions there are *less* accurate
   than the ones the guard discards, because that band has no separable region
   of its own.
4. **The guard's safety benefit is misattributed.** Risk falls under the guard,
   but for DEGRADED the reduction comes from the deterministic fail-safe, not
   from the confidence filter — which is counterproductive there.
5. **Under real thermal drift the model fails silently and dangerously.**
   Trained at 24 degC and tested at 43 degC, accuracy collapses below chance
   while confidence *rises*; the guard accepts 100% of inputs. The error is in
   the hazard direction (aged cells read as healthy). A confidence-based
   monitor cannot detect distribution shift, because the shift that corrupts
   accuracy inflates confidence.

## Verification

The closed-loop failure probability is computed two independent ways — exact
matrix analysis and PRISM model checking — which agree to within 1e-4 for every
initial band. This makes the result robust to a bug in any single
implementation.

## Figures

`python -m src.plots` writes to `results/figures/`:

- `fig1_capacity_fade` — real degradation across the four G1 cells, with bands
- `fig2_confusion` — confusion matrix with optimistic/pessimistic decomposition
- `fig3_risk_intervals` — P(premature EOL) by horizon, with confidence interval
- `fig4_guard_premise` — per-band accepted-vs-rejected accuracy (the DEGRADED
  failure)
- `fig5_thermal_drift` — accuracy collapse vs confidence rise under 43 degC drift

## Requirements

Python with numpy, pandas, scipy, scikit-learn, matplotlib, torch,
python-docx. PRISM 4.x with a Java runtime for the model-checking stage; set
`PRISM_LIB` if PRISM is not at `C:\prism-4.10.1\lib`.

On Windows/conda, if numpy raises an OpenMP duplicate-runtime error, set
`KMP_DUPLICATE_LIB_OK=TRUE` (the analysis modules set this defensively; it can
also be set once per conda environment).

## Layout

```
src/        analysis modules
data/raw/   NASA .mat files
data/processed/   generated per-cycle CSV and splits
results/    analysis outputs, figures, assurance_case.docx
models/     trained classifier and scaler
prism/      generated PRISM model and properties
```

## Provenance

The assurance argument (`results/assurance_case.docx`) and all figures are
generated from the results files, so they reproduce on rerun and cannot drift
from what the code produces. The PRISM model is generated from the measured
abstraction, so it cannot diverge from the confusion matrix.

## Scope

This is a prototype demonstrating an end-to-end assurance workflow on real
data, not a production battery-management system. Its value is methodological:
it shows how component-level machine-learning evidence propagates into a
system-level safety claim, and where that propagation reveals problems
invisible at the component level.
