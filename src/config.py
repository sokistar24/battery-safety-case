"""Central configuration for the NASA real-data assurance pipeline.

Ported from the tinysafe prototype. Paths, split fractions and the random
seed are unchanged, so every downstream module behaves identically. What
changed: the features are now summary statistics of a real discharge curve
rather than synthetic sensor channels, and the three classes are State-of-
Health bands rather than synthetic charge levels.

Reproducibility is itself an assurance claim: the evidence must be
regenerable by a third party, so all randomness draws from RANDOM_SEED.
"""

from pathlib import Path

# --- reproducibility -------------------------------------------------------
RANDOM_SEED = 20260724

# --- State-of-Health bands -------------------------------------------------
# Bands are defined as a fraction of rated capacity. NASA's end-of-life is
# 30% fade (70% remaining). The audit (Stage 1) confirmed these thresholds
# give three populated, non-trivially-separable bands on B0005.
RATED_CAPACITY = 2.0        # Ah, nominal for these 18650 cells
SOH_HEALTHY = 0.90          # >= 90% of rated -> HEALTHY (code 0)
SOH_DEGRADED = 0.80         # 80-90% -> DEGRADED (code 1); < 80% -> NEAR_EOL (code 2)

BAND_NAMES = ("HEALTHY", "DEGRADED", "NEAR_EOL")

# --- features --------------------------------------------------------------
# Summary statistics of one discharge cycle's voltage / current / temperature
# curves. The classifier infers the SoH band from these WITHOUT seeing the
# capacity. Order matters: it fixes the column order everywhere downstream.
FEATURES = (
    "volt_mean",
    "volt_min",
    "volt_std",
    "discharge_duration",   # count of measurements above 3.6 V
    "temp_max",
    "temp_rise",
    "curr_mean",
)

# --- data splits -----------------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# --- sensor noise model ----------------------------------------------------
# An on-board battery manager estimates health from noisy operational
# sensors, not from a lab-grade full-discharge curve. We model that sensing
# channel explicitly: Gaussian noise added to each feature, in units of that
# feature's standard deviation across the dataset. This is a deployment-
# realism assumption, stated as one - and it is the direct analogue of the
# camera-noise abstraction in the TaxiNet study, where perception error
# entered through the sensor rather than the label.
#
# The label is derived from the TRUE measured capacity; only the features the
# classifier sees are perturbed. So the noise produces genuine perception
# error - the classifier misreads health from a noisy signal - which is
# exactly the error the closed-loop analysis is built to quantify. Without
# it, SoH-from-a-clean-discharge-curve is near-deterministic and the analysis
# is vacuous (see probe_separability.py: ~1.0 restores a ~77% operating
# point with real off-diagonal confusion).
SENSOR_NOISE_SD = 1.0        # in per-feature standard-deviation units
NOISE_SEED = 20260724

# --- paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = PROJECT_ROOT / "models"
