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

# AOI detection parameters (I have chosen such parameters after testing)
AOI_METHOD = "dbscan"
DBSCAN_EPS_PX = 20.0
DBSCAN_MIN_SAMPLES = 2

# Agglomerative clustering: INITIAL values for exploration, not validated optima.
# Complete linkage uses the maximum distance between members of two clusters.
AGGLOMERATIVE_DISTANCE_THRESHOLD_PX = 30.0
AGGLOMERATIVE_LINKAGE = "complete"
# Postprocessing: discard clusters containing fewer than this many fixations.
AGGLOMERATIVE_MIN_CLUSTER_SIZE = 2