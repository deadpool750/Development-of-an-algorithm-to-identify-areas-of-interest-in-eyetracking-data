from pathlib import Path
import numpy as np


# Screen configuration
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1200

SCREEN_DIAGONAL = np.sqrt(
    SCREEN_WIDTH ** 2 + SCREEN_HEIGHT ** 2
)


# Eye-tracking analysis parameters
DISPERSION_THRESHOLD = 35.0
MIN_FIXATION_DURATION_MS = 100.0
MAX_SAMPLE_GAP_MS = 20.0

TIME_BIN_MS = 25


# Project directories
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")

OUTPUT_DIR.mkdir(exist_ok=True)

# AOI detection parameters (fixed after preliminary sensitivity analysis)
AOI_METHOD = "dbscan"
DBSCAN_EPS_PX = 20.0
DBSCAN_MIN_SAMPLES = 2

# Agglomerative clustering: INITIAL values for exploration, not validated optima.
# Complete linkage uses the maximum distance between members of two clusters.
AGGLOMERATIVE_DISTANCE_THRESHOLD_PX = 30.0
AGGLOMERATIVE_LINKAGE = "complete"
# Postprocessing: discard clusters containing fewer than this many fixations.
AGGLOMERATIVE_MIN_CLUSTER_SIZE = 2

# Settings used for the three-method comparison in the thesis.
THESIS_AGGLOMERATIVE_PARAMETERS = {
    "distance_threshold_px": 40.0,
    "linkage": "average",
    "min_cluster_size": 2,
}

# GMM: exploratory defaults; tune on independent validation data.
# Number of components is selected by minimum BIC for each trial.
GMM_MAX_COMPONENTS = 6
GMM_COVARIANCE_TYPE = "diag"
GMM_MIN_CLUSTER_SIZE = 2
GMM_MIN_CONFIDENCE = 0.0  # no posterior-based rejection at baseline
GMM_REG_COVAR = 1.0        # variance regularization, px^2
GMM_N_INIT = 3
GMM_RANDOM_STATE = 42
