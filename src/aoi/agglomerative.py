"""Trial-wise AOI detection with distance-threshold agglomerative clustering.

The input contains ONE row per fixation (not gaze samples).  Clustering is
independent for each trial and optionally each participant. Uses fixation
centres in screen pixels, not timestamps or fixation durations.

Unlike DBSCAN, agglomerative clustering itself has no noise label.  We mark
clusters containing fewer than ``min_cluster_size`` fixations as noise *after*
clustering, an explicit postprocessing rule to make outputs comparable.

The result schema matches src.aoi.dbscan.detect_aois_dbscan.  AOIs here are
spatial fixation clusters, NOT independently validated character boundaries.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from config import (
    AGGLOMERATIVE_DISTANCE_THRESHOLD_PX,
    AGGLOMERATIVE_LINKAGE,
    AGGLOMERATIVE_MIN_CLUSTER_SIZE,
)
from src.aoi.dbscan import AOI_COLUMNS, REQUIRED_COLUMNS

LINKAGE_OPTIONS = ("complete", "average", "single")


def detect_aois_agglomerative(
    fixations_df: pd.DataFrame,
    *,
    distance_threshold_px: float = AGGLOMERATIVE_DISTANCE_THRESHOLD_PX,
    linkage: str = AGGLOMERATIVE_LINKAGE,
    min_cluster_size: int = AGGLOMERATIVE_MIN_CLUSTER_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign AOIs per participant/trial using Euclidean hierarchical clustering.

    A positive ``distance_threshold_px`` stops merges at the specified linkage
    distance; no fixed number of clusters is supplied. ``complete`` linkage
    measures the greatest pairwise distance between groups. ``average`` uses
    mean pairwise distance; ``single`` the smallest pairwise distance.

    A cluster with fewer than ``min_cluster_size`` members is re-labeled -1
    with status ``noise``. Invalid coordinates/trial IDs have status ``invalid``.
    AOI_ID is local to each trial, ordered left to right by cluster centroid.

    Returns (labeled_fixations, aoi_summary) with the DBSCAN output columns.
    The caller's DataFrame is not mutated.
    """
    if not isinstance(fixations_df, pd.DataFrame):
        raise TypeError("fixations_df must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_COLUMNS) - set(fixations_df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    try:
        distance_threshold_px = float(distance_threshold_px)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("distance_threshold_px must be finite and > 0") from exc
    if not math.isfinite(distance_threshold_px) or distance_threshold_px <= 0:
        raise ValueError("distance_threshold_px must be finite and > 0")
    if not isinstance(linkage, str) or linkage not in LINKAGE_OPTIONS:
        raise ValueError(f"linkage must be one of {LINKAGE_OPTIONS}")
    if (isinstance(min_cluster_size, bool) or not isinstance(min_cluster_size, Integral)
            or min_cluster_size < 1):
        raise ValueError("min_cluster_size must be a positive integer")

    labelled = fixations_df.copy(deep=True).reset_index(drop=True)
    labelled["AOI_ID"] = -1
    labelled["AOI_STATUS"] = "invalid"

    group_cols = ["TRIAL_INDEX"]
    if "PARTICIPANT_ID" in labelled.columns:
        group_cols.insert(0, "PARTICIPANT_ID")
    if "FIXATION_ID" in labelled.columns:
        ids_present = labelled["FIXATION_ID"].notna()
        if labelled.loc[ids_present].duplicated(group_cols + ["FIXATION_ID"]).any():
            raise ValueError(
                "Duplicate FIXATION_ID within a participant/trial: "
                "pass one row per fixation, not gaze samples"
            )

    xs = pd.to_numeric(labelled["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(labelled["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(xs) & np.isfinite(ys) & labelled["TRIAL_INDEX"].notna().to_numpy()
    if "PARTICIPANT_ID" in labelled.columns:
        valid &= labelled["PARTICIPANT_ID"].notna().to_numpy()
    labelled.loc[valid, "AOI_STATUS"] = "noise"

    for _, group in labelled.loc[valid].groupby(group_cols, sort=False, dropna=False):
        positions = group.index.to_numpy(dtype=int)
        if len(positions) < min_cluster_size:
            continue

        coords = np.column_stack([xs[positions], ys[positions]])
        # Sorting makes tie resolution and cluster numbering more reproducible.
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        if len(positions) == 1:
            labels_sorted = np.array([0], dtype=int)
        else:
            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold_px,
                compute_full_tree=True,
                linkage=linkage,
            )
            labels_sorted = model.fit_predict(coords[order])
        labels = np.empty_like(labels_sorted)
        labels[order] = labels_sorted

        # Singleton (or undersized) hierarchical clusters are noise by convention.
        cluster_ids, counts = np.unique(labels, return_counts=True)
        keep = set(int(cid) for cid, n in zip(cluster_ids, counts) if n >= min_cluster_size)
        centroids = {
            cid: tuple(coords[labels == cid].mean(axis=0))
            for cid in keep
        }
        ordered = sorted(keep, key=lambda cid: (centroids[cid][0], centroids[cid][1]))
        normalized = {cid: index for index, cid in enumerate(ordered)}
        mapped = np.array([normalized.get(int(label), -1) for label in labels], dtype=int)
        labelled.loc[positions, "AOI_ID"] = mapped
        labelled.loc[positions[mapped >= 0], "AOI_STATUS"] = "cluster"

    summary_rows = []
    clustered = labelled.loc[labelled["AOI_ID"] >= 0]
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
