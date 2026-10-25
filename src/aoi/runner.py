"""Stable entry point for AOI detection algorithms.

Only DBSCAN is implemented so far. Future Agglomerative and GMM methods
will reuse the same return schema: (labelled_fixations, aoi_summary).
"""
from __future__ import annotations

import pandas as pd

from config import AOI_METHOD, DBSCAN_EPS_PX, DBSCAN_MIN_SAMPLES
from src.aoi.dbscan import detect_aois_dbscan

AVAILABLE_AOI_METHODS = ("dbscan",)


def resolve_aoi_parameters(method: str, overrides: dict | None = None) -> dict:
    """Combine method defaults with explicit overrides, for metadata/reproducibility."""
    selected = method.strip().lower()
    if selected not in AVAILABLE_AOI_METHODS:
        raise ValueError(
            f"Unknown or not-yet-implemented AOI method: {selected!r}. "
            f"Available methods: {', '.join(AVAILABLE_AOI_METHODS)}"
        )
    if selected == "dbscan":
        defaults = {"eps_px": DBSCAN_EPS_PX, "min_samples": DBSCAN_MIN_SAMPLES}
    else:
        defaults = {}  # Future methods register their parameters here.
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
    """Run the selected AOI method on one-row-per-fixation data.

    Currently supported parameters for DBSCAN: eps_px and min_samples.
    All future algorithms must return AOI_ID and AOI_STATUS on fixations,
    and one summary row per discovered AOI.
    """
    selected = AOI_METHOD if method is None else method
    if not isinstance(selected, str):
        raise ValueError("AOI method must be a string")
    selected = selected.strip().lower()

    effective_parameters = resolve_aoi_parameters(selected, parameters)
    if selected == "dbscan":
        return detect_aois_dbscan(fixations_df, **effective_parameters)

    # Add future methods here: agglomerative, GMM, etc.
    raise NotImplementedError(f"AOI method {selected!r} is not implemented")
