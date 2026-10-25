"""Detect data-driven spatial Areas of Interest (AOIs) using DBSCAN.

The input contains one row *per fixation*, not one row per gaze sample.
Clustering is independent for each trial, and for each participant when a
PARTICIPANT_ID column is available. The algorithm uses fixation centres in
screen pixels and does not use time or fixation duration to form clusters.

AOI_ID is local to a participant/trial; -1 means unassigned (noise or invalid).
AOI_STATUS distinguishes genuine DBSCAN noise from invalid coordinates/trials.
The AOIs are *clusters of observed fixations*, not reconstructed character AOIs.
"""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from config import DBSCAN_EPS_PX, DBSCAN_MIN_SAMPLES


DEFAULT_EPS_PX = DBSCAN_EPS_PX
DEFAULT_MIN_SAMPLES = DBSCAN_MIN_SAMPLES

REQUIRED_COLUMNS = ("TRIAL_INDEX", "FIXATION_X", "FIXATION_Y")
AOI_COLUMNS = (
    "TRIAL_INDEX",
    "AOI_ID",
    "N_FIXATIONS",
    "AOI_CENTER_X",
    "AOI_CENTER_Y",
    "FIXATION_X_MIN",
    "FIXATION_X_MAX",
    "FIXATION_Y_MIN",
    "FIXATION_Y_MAX",
    "TOTAL_FIXATION_DURATION_MS",
)


def detect_aois_dbscan(
    fixations_df: pd.DataFrame,
    *,
    eps_px: float = DEFAULT_EPS_PX,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign DBSCAN AOI labels to fixation centres, trial by trial.

    Parameters
    ----------
    fixations_df:
        One row per fixation, containing TRIAL_INDEX, FIXATION_X, FIXATION_Y.
        Optionally supports PARTICIPANT_ID, DURATION_MS, START_TIMESTAMP,
        END_TIMESTAMP, FIXATION_ID, TrialTextShown and any additional columns.
    eps_px:
        Radius of a DBSCAN neighbourhood, in screen pixels. Not the I-DT
        dispersion threshold. Must be finite and strictly positive.
    min_samples:
        Number of fixation centres required in an eps-neighbourhood, including
        the centre itself. Each fixation has weight 1 regardless of duration.

    Returns
    -------
    labelled_fixations:
        Copy of the input, in original row order, with AOI_ID and AOI_STATUS.
        AOI_ID is assigned independently in each participant/trial, numbered
        0, 1, ... from left to right by cluster mean X (then Y).
        -1 indicates no assigned AOI. AOI_STATUS is one of 'cluster', 'noise',
        or 'invalid'. Invalid includes non-finite X/Y or a missing trial ID.
    aoi_summary:
        One row per discovered AOI with centroid, bounding range of fixation
        centres and total fixation duration. DURATION_MS is optional; if it
        is absent the total duration is NaN (not zero). No summary row is
        generated for noise/invalid fixations.

    Notes
    -----
    - Temporal visits are not segmented here: revisits to the same area receive
      the same spatial AOI_ID. Sequence analysis must use START_TIMESTAMP later.
    - A cluster bounding range describes fixation positions, not glyph geometry.
    - DBSCAN's density connectivity can merge neighbouring characters or an
      entire line of text into one AOI. Character AOIs need a separate method.
    """
    if not isinstance(fixations_df, pd.DataFrame):
        raise TypeError("fixations_df must be a pandas DataFrame")

    missing = sorted(set(REQUIRED_COLUMNS).difference(fixations_df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    try:
        eps_px = float(eps_px)
    except (TypeError, ValueError) as exc:
        raise ValueError("eps_px must be a finite positive number") from exc
    if not math.isfinite(eps_px) or eps_px <= 0:
        raise ValueError("eps_px must be a finite positive number")
    if isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")

    # Work with positional indexes so duplicate external DataFrame indexes do
    # not break assignments. The input is never mutated.
    labelled = fixations_df.copy(deep=True).reset_index(drop=True)
    labelled["AOI_ID"] = -1
    labelled["AOI_STATUS"] = "invalid"

    group_cols = ["TRIAL_INDEX"]
    if "PARTICIPANT_ID" in labelled.columns:
        group_cols.insert(0, "PARTICIPANT_ID")

    # Guard against accidentally passing per-sample rows, where FIXATION_ID
    # appears repeatedly. Such duplication would distort density estimates.
    if "FIXATION_ID" in labelled.columns:
        nonmissing_ids = labelled["FIXATION_ID"].notna()
        if labelled.loc[nonmissing_ids].duplicated(group_cols + ["FIXATION_ID"]).any():
            raise ValueError(
                "Duplicate FIXATION_ID within a participant/trial: "
                "pass one row per fixation, not gaze samples"
            )

    xs = pd.to_numeric(labelled["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(labelled["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    valid_coord = np.isfinite(xs) & np.isfinite(ys)
    valid_trial = labelled["TRIAL_INDEX"].notna().to_numpy(copy=True)
    if "PARTICIPANT_ID" in labelled.columns:
        valid_trial &= labelled["PARTICIPANT_ID"].notna().to_numpy()

    valid = valid_coord & valid_trial
    labelled.loc[valid, "AOI_STATUS"] = "noise"

    for _, group in labelled.loc[valid].groupby(group_cols, sort=False, dropna=False):
        positions = group.index.to_numpy(dtype=int)
        if len(positions) < min_samples:
            continue

        coords = np.column_stack((xs[positions], ys[positions]))
        # Coordinate ordering makes border-point assignment less sensitive to
        # input row ordering. Cluster numbering is normalized below.
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        labels_sorted = DBSCAN(eps=eps_px, min_samples=min_samples, metric="euclidean").fit_predict(coords[order])
        labels = np.empty_like(labels_sorted)
        labels[order] = labels_sorted

        cluster_ids = np.unique(labels[labels >= 0])
        centroids = {
            int(raw_id): tuple(coords[labels == raw_id].mean(axis=0))
            for raw_id in cluster_ids
        }
        ordered_ids = sorted(cluster_ids, key=lambda cid: (centroids[int(cid)][0], centroids[int(cid)][1]))
        id_map = {int(raw_id): new_id for new_id, raw_id in enumerate(ordered_ids)}
        mapped = np.array([id_map.get(int(label), -1) for label in labels], dtype=int)
        labelled.loc[positions, "AOI_ID"] = mapped
        labelled.loc[positions[mapped >= 0], "AOI_STATUS"] = "cluster"

    summary_rows: list[dict] = []
    clustered = labelled[labelled["AOI_ID"] >= 0]
    if not clustered.empty:
        for keys, cluster in clustered.groupby(group_cols + ["AOI_ID"], sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            record = dict(zip(group_cols + ["AOI_ID"], keys))
            cx = pd.to_numeric(cluster["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
            cy = pd.to_numeric(cluster["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
            record.update({
                "N_FIXATIONS": int(len(cluster)),
                "AOI_CENTER_X": float(np.mean(cx)),
                "AOI_CENTER_Y": float(np.mean(cy)),
                "FIXATION_X_MIN": float(np.min(cx)),
                "FIXATION_X_MAX": float(np.max(cx)),
                "FIXATION_Y_MIN": float(np.min(cy)),
                "FIXATION_Y_MAX": float(np.max(cy)),
                "TOTAL_FIXATION_DURATION_MS": (
                    float(pd.to_numeric(cluster["DURATION_MS"], errors="coerce").sum(min_count=1))
                    if "DURATION_MS" in cluster.columns else float("nan")
                ),
            })
            if "TrialTextShown" in cluster.columns:
                record["TrialTextShown"] = cluster["TrialTextShown"].iloc[0]
            summary_rows.append(record)

    summary_cols = (
        (["PARTICIPANT_ID"] if "PARTICIPANT_ID" in labelled.columns else [])
        + list(AOI_COLUMNS)
        + (["TrialTextShown"] if "TrialTextShown" in labelled.columns else [])
    )
    summary = pd.DataFrame(summary_rows, columns=summary_cols)
    return labelled, summary
