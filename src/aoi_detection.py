"""Backward compatibility for older AOI scripts.

New code should import from src.aoi.dbscan or src.aoi.runner.
Existing tests/dbscan_parameter_grid.py and visuals/visualize_aoi.py
still import from here and remain functional.
"""
from src.aoi.dbscan import (
    AOI_COLUMNS,
    DEFAULT_EPS_PX,
    DEFAULT_MIN_SAMPLES,
    REQUIRED_COLUMNS,
    detect_aois_dbscan,
)

__all__ = [
    "AOI_COLUMNS",
    "DEFAULT_EPS_PX",
    "DEFAULT_MIN_SAMPLES",
    "REQUIRED_COLUMNS",
    "detect_aois_dbscan",
]
