"""Spatial AOI detection using a Gaussian Mixture Model (GMM).

Input: one row per I-DT fixation, clustered independently per participant/trial.
The number of mixture components is selected by minimum BIC, within a bound.
This is exploratory clustering, NOT ground-truth character AOI detection.

A GMM does not detect noise by itself. Clusters with fewer than
``min_cluster_size`` assigned fixations and (optionally) low-confidence
assignments are labelled as noise through explicit postprocessing.
"""
from __future__ import annotations

import math
import warnings
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from config import (
    GMM_MAX_COMPONENTS,
    GMM_COVARIANCE_TYPE,
    GMM_MIN_CLUSTER_SIZE,
    GMM_MIN_CONFIDENCE,
    GMM_REG_COVAR,
    GMM_N_INIT,
    GMM_RANDOM_STATE,
)
from src.aoi.dbscan import REQUIRED_COLUMNS, AOI_COLUMNS

COVARIANCE_TYPES = ("diag", "full", "tied", "spherical")


def detect_aois_gmm(
    fixations_df: pd.DataFrame,
    *,
    max_components: int = GMM_MAX_COMPONENTS,
    covariance_type: str = GMM_COVARIANCE_TYPE,
    min_cluster_size: int = GMM_MIN_CLUSTER_SIZE,
    min_confidence: float = GMM_MIN_CONFIDENCE,
    reg_covar: float = GMM_REG_COVAR,
    n_init: int = GMM_N_INIT,
    random_state: int = GMM_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (labelled_fixations, aoi_summary), matching DBSCAN's schema.

    ``max_components`` is an upper bound, not a required number of AOIs.
    BIC selects k=1,...,min(max_components, n//min_cluster_size, unique_xy).
    The cap n//min_cluster_size is a conservative complexity guard, but EM
    may still produce clusters smaller than min_cluster_size. Such clusters
    are dropped after fitting (and do not trigger BIC refitting).

    Default diag covariance and a 1-pixel^2 diagonal regularizer limit
    numerical instability on short trials; these choices need sensitivity
    analysis before being regarded as optimal.
    """
    if not isinstance(fixations_df, pd.DataFrame):
        raise TypeError("fixations_df must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_COLUMNS) - set(fixations_df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for key, val in (
        ("max_components", max_components),
        ("min_cluster_size", min_cluster_size),
        ("n_init", n_init),
    ):
        if isinstance(val, bool) or not isinstance(val, Integral) or val < 1:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    if covariance_type not in COVARIANCE_TYPES:
        raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
    if not math.isfinite(float(reg_covar)) or reg_covar <= 0:
        raise ValueError("reg_covar must be finite and > 0")
    if not math.isfinite(float(min_confidence)) or not 0 <= min_confidence < 1:
        raise ValueError("min_confidence must be in [0, 1)")

    labelled = fixations_df.copy(deep=True).reset_index(drop=True)
    labelled["AOI_ID"] = -1
    labelled["AOI_STATUS"] = "invalid"
    labelled["GMM_CONFIDENCE"] = np.nan
    labelled["GMM_N_COMPONENTS"] = pd.Series(pd.NA, index=labelled.index, dtype="Int64")
    labelled["GMM_BIC"] = np.nan

    groups = ["TRIAL_INDEX"]
    if "PARTICIPANT_ID" in labelled.columns:
        groups.insert(0, "PARTICIPANT_ID")

    if "FIXATION_ID" in labelled.columns:
        present = labelled["FIXATION_ID"].notna()
        if labelled.loc[present].duplicated(groups + ["FIXATION_ID"]).any():
            raise ValueError("Duplicate FIXATION_ID within participant/trial: expected one row per fixation")

    xs = pd.to_numeric(labelled["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(labelled["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(xs) & np.isfinite(ys) & labelled["TRIAL_INDEX"].notna().to_numpy()
    if "PARTICIPANT_ID" in labelled.columns:
        valid &= labelled["PARTICIPANT_ID"].notna().to_numpy()
    labelled.loc[valid, "AOI_STATUS"] = "noise"

    for _, group in labelled.loc[valid].groupby(groups, sort=False, dropna=False):
        indexes = group.index.to_numpy(dtype=int)
        n = len(indexes)
        if n < min_cluster_size:
            continue
        coords = np.column_stack((xs[indexes], ys[indexes]))
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        x_sorted = coords[order]
        unique_n = len(np.unique(x_sorted, axis=0))
        k_max = min(max_components, n // min_cluster_size, unique_n)
        if k_max < 1:
            continue

        best_model = None
        best_bic = np.inf
        best_k = None
        # Use the SAME seeds per trial/candidate for reproducibility.
        for k in range(1, k_max + 1):
            model = GaussianMixture(
                n_components=k,
                covariance_type=covariance_type,
                reg_covar=reg_covar,
                n_init=n_init,
                random_state=random_state,
                max_iter=300,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                try:
                    model.fit(x_sorted)
                    bic = float(model.bic(x_sorted))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
            if not model.converged_ or not math.isfinite(bic):
                continue
            if bic < best_bic:
                best_bic = bic
                best_model = model
                best_k = k

        if best_model is None:
            raise RuntimeError(
                "GMM did not converge for any candidate component count "
                f"in participant/trial group {group[groups].iloc[0].to_dict()}"
            )

        proba_sorted = best_model.predict_proba(x_sorted)
        lab_sorted = np.argmax(proba_sorted, axis=1).astype(int)
        confidence_sorted = np.max(proba_sorted, axis=1)
        lab = np.empty(n, dtype=int)
        confidence = np.empty(n, dtype=float)
        lab[order] = lab_sorted
        confidence[order] = confidence_sorted

        # Apply confidence threshold and discard small predicted components.
        lab[confidence < min_confidence] = -1
        non_noise = lab[lab >= 0]
        if len(non_noise):
            component_ids, counts = np.unique(non_noise, return_counts=True)
            kept = {int(cid) for cid, count in zip(component_ids, counts)
                    if count >= min_cluster_size}
            centers = {cid: tuple(coords[lab == cid].mean(axis=0)) for cid in kept}
            ordered = sorted(kept, key=lambda cid: (centers[cid][0], centers[cid][1]))
            id_map = {cid: j for j, cid in enumerate(ordered)}
            mapped = np.array([id_map.get(int(cid), -1) for cid in lab], dtype=int)
        else:
            mapped = np.full(n, -1, dtype=int)

        labelled.loc[indexes, "AOI_ID"] = mapped
        labelled.loc[indexes[mapped >= 0], "AOI_STATUS"] = "cluster"
        labelled.loc[indexes, "GMM_CONFIDENCE"] = confidence
        labelled.loc[indexes, "GMM_N_COMPONENTS"] = int(best_k)
        labelled.loc[indexes, "GMM_BIC"] = best_bic

    rows = []
    assigned = labelled[labelled["AOI_ID"] >= 0]
    for keys, part in assigned.groupby(groups + ["AOI_ID"], sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        item = dict(zip(groups + ["AOI_ID"], keys))
        xx = part["FIXATION_X"].to_numpy(dtype=float)
        yy = part["FIXATION_Y"].to_numpy(dtype=float)
        item.update({
            "N_FIXATIONS": int(len(part)),
            "AOI_CENTER_X": float(xx.mean()),
            "AOI_CENTER_Y": float(yy.mean()),
            "FIXATION_X_MIN": float(xx.min()),
            "FIXATION_X_MAX": float(xx.max()),
            "FIXATION_Y_MIN": float(yy.min()),
            "FIXATION_Y_MAX": float(yy.max()),
            "TOTAL_FIXATION_DURATION_MS": (
                float(pd.to_numeric(part["DURATION_MS"], errors="coerce").sum(min_count=1))
                if "DURATION_MS" in part.columns else np.nan
            ),
            "GMM_MEAN_CONFIDENCE": float(part["GMM_CONFIDENCE"].mean()),
        })
        if "TrialTextShown" in part.columns:
            item["TrialTextShown"] = part["TrialTextShown"].iloc[0]
        rows.append(item)

    columns = (
        (["PARTICIPANT_ID"] if "PARTICIPANT_ID" in labelled.columns else [])
        + list(AOI_COLUMNS)
        + (["TrialTextShown"] if "TrialTextShown" in labelled.columns else [])
        + ["GMM_MEAN_CONFIDENCE"]
    )
    return labelled, pd.DataFrame(rows, columns=columns)
