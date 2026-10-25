"""Shared AOI algorithm entry point (DBSCAN and Agglomerative Clustering)."""
from __future__ import annotations

import pandas as pd

from config import (
    AOI_METHOD,
    DBSCAN_EPS_PX,
    DBSCAN_MIN_SAMPLES,
    AGGLOMERATIVE_DISTANCE_THRESHOLD_PX,
    AGGLOMERATIVE_LINKAGE,
    AGGLOMERATIVE_MIN_CLUSTER_SIZE,
)
from src.aoi.dbscan import detect_aois_dbscan
from src.aoi.agglomerative import detect_aois_agglomerative

AVAILABLE_AOI_METHODS = ("dbscan", "agglomerative")


def resolve_aoi_parameters(method: str, overrides: dict | None = None) -> dict:
    """Return effective algorithm parameters, including documented defaults."""
    if not isinstance(method, str):
        raise ValueError("AOI method must be a string")
    selected = method.strip().lower()
    if selected not in AVAILABLE_AOI_METHODS:
        raise ValueError(
            f"Unknown or not-yet-implemented AOI method: {selected!r}. "
            f"Available methods: {', '.join(AVAILABLE_AOI_METHODS)}"
        )
    if selected == "dbscan":
        defaults = {"eps_px": DBSCAN_EPS_PX, "min_samples": DBSCAN_MIN_SAMPLES}
    else:
        defaults = {
            "distance_threshold_px": AGGLOMERATIVE_DISTANCE_THRESHOLD_PX,
            "linkage": AGGLOMERATIVE_LINKAGE,
            "min_cluster_size": AGGLOMERATIVE_MIN_CLUSTER_SIZE,
        }
    provided = dict(overrides or {})
    unexpected = set(provided) - set(defaults)
    if unexpected:
        raise ValueError(f"Unexpected parameters for {selected}: {sorted(unexpected)}")
    defaults.update(provided)
    return defaults


def run_aoi_detection(
    fixations_df: pd.DataFrame,
    *,
    method: str | None = None,
    **parameters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (labeled_fixations, aoi_summary) using the selected method."""
    selected = AOI_METHOD if method is None else method
    effective = resolve_aoi_parameters(selected, parameters)
    selected = selected.strip().lower()
    if selected == "dbscan":
        return detect_aois_dbscan(fixations_df, **effective)
    if selected == "agglomerative":
        return detect_aois_agglomerative(fixations_df, **effective)
    raise NotImplementedError(f"AOI method {selected!r} is not implemented")
