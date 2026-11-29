"""Final reproducible comparison of DBSCAN, Agglomerative and GMM on I-DT fixations.

Run from project root:
    python experiments/compare_aoi_methods.py
    python experiments/compare_aoi_methods.py --participants 1 --plot-participant 1 --plot-trials 1 3 10 57 58 83 --offset-y 40
    python experiments/compare_aoi_methods.py --stability --stability-trials-per-participant 2 --stability-repeats 5

The comparison uses the thesis agglomerative profile by default. To apply it
to a participant's saved I-DT fixations with the main pipeline, run:
    python main.py 01 --aoi-only --agg-profile thesis-comparison

No I-DT recalculation and no modifications to the existing pipeline outputs.
AOIs are spatial fixation clusters, NOT verified character-level AOIs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.aoi.dbscan import detect_aois_dbscan
from src.aoi.agglomerative import detect_aois_agglomerative
from src.aoi.gmm import detect_aois_gmm
from src.categories import categorize_stimulus
from config import (
    GMM_MAX_COMPONENTS, GMM_COVARIANCE_TYPE, GMM_MIN_CLUSTER_SIZE,
    GMM_MIN_CONFIDENCE, GMM_REG_COVAR, GMM_N_INIT, GMM_RANDOM_STATE,
    SCREEN_WIDTH, SCREEN_HEIGHT, THESIS_AGGLOMERATIVE_PARAMETERS,
)


METHODS = ("DBSCAN", "Agglomerative", "GMM")
FIXATION_BINS = ("01-05", "06-15", "16-30", "31+")


def fixation_bin(n):
    return "01-05" if n <= 5 else "06-15" if n <= 15 else "16-30" if n <= 30 else "31+"


def discover_files(input_dir: Path, participants):
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    found = {}
    for path in sorted(input_dir.glob("[0-9][0-9]/[0-9][0-9]_fixations.csv")):
        pid = path.parent.name
        if path.name != f"{pid}_fixations.csv":
            continue
        if pid in found:
            raise ValueError(f"Duplicate fixation CSV for participant {pid}")
        found[pid] = path
    if participants is not None:
        wanted = {f"{pid:02d}" for pid in participants}
        missing = sorted(wanted - set(found))
        if missing:
            raise FileNotFoundError(f"No I-DT fixation CSV for: {missing}")
        found = {pid: p for pid, p in found.items() if pid in wanted}
    if not found:
        raise FileNotFoundError("No output/XX/XX_fixations.csv files found")
    return found


def method_parameters(args):
    return {
        "DBSCAN": {"eps_px": 20.0, "min_samples": 2},
        "Agglomerative": {
            "distance_threshold_px": args.agg_distance,
            "linkage": args.agg_linkage,
            "min_cluster_size": THESIS_AGGLOMERATIVE_PARAMETERS["min_cluster_size"],
        },
        "GMM": {
            "max_components": GMM_MAX_COMPONENTS,
            "covariance_type": GMM_COVARIANCE_TYPE,
            "min_cluster_size": GMM_MIN_CLUSTER_SIZE,
            "min_confidence": GMM_MIN_CONFIDENCE,
            "reg_covar": GMM_REG_COVAR,
            "n_init": GMM_N_INIT,
            "random_state": GMM_RANDOM_STATE,
        },
    }


def run_method(df: pd.DataFrame, method: str, parameters: dict):
    if method == "DBSCAN":
        return detect_aois_dbscan(df, **parameters)
    if method == "Agglomerative":
        return detect_aois_agglomerative(df, **parameters)
    if method == "GMM":
        return detect_aois_gmm(df, **parameters)
    raise ValueError(f"Unknown method: {method}")


def trial_metrics(labelled: pd.DataFrame, summary: pd.DataFrame):
    status = labelled["AOI_STATUS"]
    valid = status.ne("invalid").to_numpy(dtype=bool)
    assigned = labelled["AOI_ID"].to_numpy(dtype=int) >= 0
    n_valid = int(valid.sum())
    n_assigned = int(assigned.sum())
    n_noise = int(status.eq("noise").sum())
    labels = labelled["AOI_ID"].to_numpy(dtype=int)
    coordinates = labelled[["FIXATION_X", "FIXATION_Y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    clusters = np.unique(labels[assigned])
    sizes = pd.Series(labels[assigned]).value_counts() if n_assigned else pd.Series(dtype=int)
    largest = int(sizes.max()) if len(sizes) else 0
    compactness = np.nan
    min_separation = np.nan
    silhouette = np.nan

    if n_assigned:
        centroids = np.array([coordinates[assigned & (labels == k)].mean(axis=0) for k in clusters])
        indices = np.searchsorted(clusters, labels[assigned])
        distances = np.linalg.norm(coordinates[assigned] - centroids[indices], axis=1)
        compactness = float(np.median(distances))
        if len(clusters) >= 2:
            differences = centroids[:, None, :] - centroids[None, :, :]
            centers_dist = np.sqrt(np.sum(differences ** 2, axis=2))
            tri_i, tri_j = np.triu_indices(len(clusters), k=1)
            min_separation = float(np.min(centers_dist[tri_i, tri_j]))
            if len(clusters) < n_assigned:
                silhouette = float(silhouette_score(coordinates[assigned], labels[assigned]))

    result = {
        "N_FIXATIONS": int(len(labelled)),
        "N_VALID": n_valid,
        "N_INVALID": int(len(labelled) - n_valid),
        "N_AOIS": int(len(summary)),
        "N_ASSIGNED": n_assigned,
        "N_NOISE": n_noise,
        "COVERAGE_PERCENT": 100 * n_assigned / n_valid if n_valid else np.nan,
        "NOISE_PERCENT": 100 * n_noise / n_valid if n_valid else np.nan,
        "LARGEST_CLUSTER_PERCENT_VALID": 100 * largest / n_valid if n_valid else np.nan,
        "LARGEST_CLUSTER_PERCENT_ASSIGNED": 100 * largest / n_assigned if n_assigned else np.nan,
        "MEDIAN_WITHIN_CLUSTER_DISTANCE_PX": compactness,
        "MIN_CENTROID_SEPARATION_PX": min_separation,
        "SILHOUETTE_ASSIGNED_ONLY": silhouette,
        "SILHOUETTE_ELIGIBLE": int(np.isfinite(silhouette)),
        "GMM_SELECTED_COMPONENTS": np.nan,
        "GMM_MEAN_CONFIDENCE": np.nan,
        "GMM_SELECTED_BIC": np.nan,
    }
    result["GMM_HIT_GLOBAL_CAP"] = np.nan
    if "GMM_N_COMPONENTS" in labelled:
        values = labelled["GMM_N_COMPONENTS"].dropna()
        if len(values):
            result["GMM_SELECTED_COMPONENTS"] = int(values.iloc[0])
            # Only assess the global cap on trials that could support it.
            # Short trials can be forced to smaller k by n // min_cluster_size.
            if (n_valid >= GMM_MIN_CLUSTER_SIZE * GMM_MAX_COMPONENTS
                    and len(np.unique(coordinates[valid], axis=0)) >= GMM_MAX_COMPONENTS):
                result["GMM_HIT_GLOBAL_CAP"] = int(int(values.iloc[0]) == GMM_MAX_COMPONENTS)
        conf = pd.to_numeric(labelled.loc[assigned, "GMM_CONFIDENCE"], errors="coerce").dropna()
        if len(conf):
            result["GMM_MEAN_CONFIDENCE"] = float(conf.mean())
        bics = pd.to_numeric(labelled["GMM_BIC"], errors="coerce").dropna()
        if len(bics):
            result["GMM_SELECTED_BIC"] = float(bics.iloc[0])
    return result


def aggregate(rows: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    records = []
    for keys, group in rows.groupby(group_cols, sort=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        valid = int(group["N_VALID"].sum())
        assigned = int(group["N_ASSIGNED"].sum())
        silhouette = group["SILHOUETTE_ASSIGNED_ONLY"].dropna()
        distances = group["MEDIAN_WITHIN_CLUSTER_DISTANCE_PX"].dropna()
        candidate = group["GMM_SELECTED_COMPONENTS"].dropna()
        gmm_cap_eligible = group["GMM_HIT_GLOBAL_CAP"].dropna()
        records.append({
            **dict(zip(group_cols, keys)),
            "N_TRIALS": int(len(group)),
            "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
            "MEAN_AOIS": float(group["N_AOIS"].mean()),
            "MEDIAN_AOIS": float(group["N_AOIS"].median()),
            "WEIGHTED_COVERAGE_PERCENT": 100 * assigned / valid if valid else np.nan,
            "WEIGHTED_NOISE_PERCENT": 100 * int(group["N_NOISE"].sum()) / valid if valid else np.nan,
            "PERCENT_ZERO_AOI": 100 * float(group["N_AOIS"].eq(0).mean()),
            "PERCENT_ONE_AOI": 100 * float(group["N_AOIS"].eq(1).mean()),
            "PERCENT_LARGEST_GE_80": 100 * float(group["LARGEST_CLUSTER_PERCENT_VALID"].ge(80).mean()),
            "PERCENT_SILHOUETTE_ELIGIBLE": 100 * float(group["SILHOUETTE_ELIGIBLE"].mean()),
            "MEAN_SILHOUETTE_ELIGIBLE_ONLY": float(silhouette.mean()) if len(silhouette) else np.nan,
            "MEDIAN_SILHOUETTE_ELIGIBLE_ONLY": float(silhouette.median()) if len(silhouette) else np.nan,
            "MEDIAN_WITHIN_CLUSTER_DISTANCE_PX": float(distances.median()) if len(distances) else np.nan,
            "MEDIAN_GMM_SELECTED_COMPONENTS": float(candidate.median()) if len(candidate) else np.nan,
            "N_GMM_CAP_ELIGIBLE_TRIALS": int(len(gmm_cap_eligible)),
            "PERCENT_GMM_HIT_GLOBAL_CAP": (100 * float(gmm_cap_eligible.mean())
                                             if len(gmm_cap_eligible) else np.nan),
        })
    return pd.DataFrame(records)


def overview_plot(overall, output: Path):
    data = overall.set_index("METHOD").reindex(METHODS)
    metrics = [
        ("MEAN_AOIS", "Mean AOIs per trial", "{:.2f}"),
        ("WEIGHTED_COVERAGE_PERCENT", "Assigned fixations [%]", "{:.1f}"),
        ("PERCENT_ONE_AOI", "Trials with exactly one AOI [%]", "{:.1f}"),
        ("PERCENT_LARGEST_GE_80", "Dominant cluster >=80% [% of trials]", "{:.1f}"),
        ("PERCENT_SILHOUETTE_ELIGIBLE", "Silhouette available [% of trials]", "{:.1f}"),
        ("MEDIAN_SILHOUETTE_ELIGIBLE_ONLY", "Median silhouette [eligible trials]", "{:.3f}"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for ax, (metric, title, fmt) in zip(axs.flat, metrics):
        values = data[metric].to_numpy(dtype=float)
        ax.bar(METHODS, np.nan_to_num(values, nan=0.0))
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        finite = values[np.isfinite(values)]
        upper = max(1.0, float(max(finite)) * 1.22) if len(finite) else 1.0
        if metric.endswith("SILHOUETTE_ELIGIBLE_ONLY"):
            ax.set_ylim(-0.25, 1.0)
        else:
            ax.set_ylim(0, upper)
        for i, val in enumerate(values):
            if np.isfinite(val):
                ax.text(i, val + (0.02 if metric.endswith("SILHOUETTE_ELIGIBLE_ONLY") else upper * 0.02), fmt.format(val), ha="center", va="bottom", fontsize=9)
            else:
                ax.text(i, 0.05, "N/A", ha="center", fontsize=9)
    fig.suptitle("AOI detection: three-method comparison (descriptive, not accuracy)", fontsize=14)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def by_bin_plot(by_bin, output: Path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    configurations = [
        ("MEAN_AOIS", "Mean AOIs"),
        ("PERCENT_LARGEST_GE_80", "Dominant cluster >=80% [%]"),
        ("WEIGHTED_COVERAGE_PERCENT", "Assigned fixations [%]"),
    ]
    for ax, (col, label) in zip(axs, configurations):
        x = np.arange(len(FIXATION_BINS))
        for method in METHODS:
            sub = by_bin.loc[by_bin["METHOD"].eq(method)].set_index("FIXATION_BIN")
            values = sub.reindex(FIXATION_BINS)[col].to_numpy(dtype=float)
            ax.plot(x, values, marker="o", linewidth=1.8, label=method)
        ax.set_xticks(x, FIXATION_BINS)
        ax.set_xlabel("Fixations in trial")
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axs[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Behavior by trial length", fontsize=13)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def by_category_plot(by_cat, output: Path):
    pivot = by_cat.pivot(index="CATEGORY", columns="METHOD", values="MEAN_AOIS").reindex(columns=METHODS)
    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.65 * len(pivot) + 1.8)), layout="constrained")
    yy = np.arange(len(pivot))
    width = 0.24
    for offset, method in zip((-1, 0, 1), METHODS):
        ax.barh(yy + offset * width, pivot[method].to_numpy(dtype=float), height=width, label=method)
    ax.set_yticks(yy, pivot.index)
    ax.invert_yaxis()
    ax.set_xlabel("Mean AOIs per trial")
    ax.set_title("Detected AOIs by stimulus category")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def agreement_plot(agreement: pd.DataFrame, output: Path):
    matrix = np.eye(3, dtype=float)
    for _, row in agreement.iterrows():
        a = METHODS.index(row["METHOD_A"])
        b = METHODS.index(row["METHOD_B"])
        matrix[a, b] = matrix[b, a] = row["MEDIAN_ARI"]
    fig, ax = plt.subplots(figsize=(5.8, 5), layout="constrained")
    image = ax.imshow(matrix, vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(3), METHODS, rotation=25, ha="right")
    ax.set_yticks(range(3), METHODS)
    for i in range(3):
        for j in range(3):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white" if matrix[i, j] < 0.55 else "black")
            else:
                ax.text(j, i, "N/A", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="Median pairwise ARI")
    ax.set_title("Agreement between methods (not accuracy)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def trial_visualization(trial_df, predictions, params, out_path, offset_x=0.0, offset_y=40.0, font_path=None, stimuli_dir="stimuli_examples"):
    # Optional illustration only: reconstruction is not a ground-truth reference.
    from visuals.visualize_aoi import make_background
    stimulus = next((str(v) for v in trial_df.get("TrialTextShown", pd.Series(dtype=object)).dropna() if str(v).strip()), f"Trial {trial_df['TRIAL_INDEX'].iloc[0]}")
    image, bounds, source = make_background(stimulus, SCREEN_WIDTH, SCREEN_HEIGHT, stimuli_dir, font_path, offset_x, offset_y)
    coord = trial_df[["FIXATION_X", "FIXATION_Y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    good = coord[np.isfinite(coord).all(axis=1)]
    xx = good[:, 0].tolist() if len(good) else []
    yy = good[:, 1].tolist() if len(good) else []
    if bounds is not None:
        xx.extend((bounds[0], bounds[2]))
        yy.extend((bounds[1], bounds[3]))
    xmin = max(0, min(xx) - 65) if xx else 0
    xmax = min(SCREEN_WIDTH, max(xx) + 65) if xx else SCREEN_WIDTH
    ymin = max(0, min(yy) - 55) if yy else 0
    ymax = min(SCREEN_HEIGHT, max(yy) + 55) if yy else SCREEN_HEIGHT
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8), layout="constrained")
    for ax, method in zip(axs, METHODS):
        labelled, summary = predictions[method]
        points = labelled[["FIXATION_X", "FIXATION_Y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        ax.imshow(image, extent=(0, SCREEN_WIDTH, SCREEN_HEIGHT, 0), origin="upper")
        if bounds is not None:
            ax.add_patch(Rectangle((bounds[0], bounds[1]), bounds[2]-bounds[0], bounds[3]-bounds[1], fill=False, edgecolor="crimson", ls="--", lw=1))
        ids = sorted(labelled.loc[labelled["AOI_ID"].ge(0), "AOI_ID"].unique())
        colors = plt.get_cmap("tab20")
        for j, cid in enumerate(ids):
            member = labelled["AOI_ID"].eq(cid).to_numpy(dtype=bool)
            ax.scatter(points[member, 0], points[member, 1], s=20, color=colors(j % 20), edgecolor="white", linewidth=0.5, alpha=0.85)
        noise = labelled["AOI_STATUS"].eq("noise").to_numpy(dtype=bool)
        if noise.any():
            ax.scatter(points[noise, 0], points[noise, 1], s=30, c="dimgray", marker="x")
        for _, entry in summary.iterrows():
            ax.plot(entry["AOI_CENTER_X"], entry["AOI_CENTER_Y"], "k+", markersize=7, markeredgewidth=1.3)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{method} | {len(summary)} AOIs | {int(noise.sum())} noise", fontsize=10)
        ax.set_xlabel("X [px]")
    axs[0].set_ylabel("Y [px]")
    fig.suptitle(f"Participant {trial_df['PARTICIPANT_ID'].iloc[0]}, trial {trial_df['TRIAL_INDEX'].iloc[0]}, {stimulus}\n{source} | + centroid, x noise | common axes", fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fair descriptive comparison of DBSCAN, Agglomerative and GMM on the same fixation data")
    parser.add_argument("--input-dir", type=Path, default=Path("output"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/comparison"))
    parser.add_argument("--participants", type=int, nargs="+", default=None)
    parser.add_argument("--agg-linkage", choices=("average", "complete", "single"),
                        default=THESIS_AGGLOMERATIVE_PARAMETERS["linkage"])
    parser.add_argument("--agg-distance", type=float,
                        default=THESIS_AGGLOMERATIVE_PARAMETERS["distance_threshold_px"])
    parser.add_argument("--plot-participant", type=int, default=None)
    parser.add_argument("--plot-trials", type=int, nargs="+", default=None)
    parser.add_argument("--offset-x", type=float, default=0.0)
    parser.add_argument("--offset-y", type=float, default=40.0)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--stimuli-dir", default="stimuli_examples")
    parser.add_argument("--stability", action="store_true", help="Optional coordinate-perturbation stability experiment on a per-participant sample")
    parser.add_argument("--stability-trials-per-participant", type=int, default=2)
    parser.add_argument("--stability-repeats", type=int, default=5)
    parser.add_argument("--stability-sigma", type=float, default=5.0, help="Gaussian jitter SD in pixels, separately on X and Y")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.agg_distance <= 0 or not np.isfinite(args.agg_distance):
        parser.error("--agg-distance must be > 0 and finite")
    if args.plot_trials and args.plot_participant is None:
        parser.error("--plot-trials requires --plot-participant")
    if args.plot_participant is not None and not args.plot_trials:
        parser.error("--plot-participant requires --plot-trials")
    if args.stability and (args.stability_trials_per_participant < 1 or args.stability_repeats < 1 or args.stability_sigma <= 0):
        parser.error("Invalid stability settings")
    paths = discover_files(args.input_dir, args.participants)
    if args.plot_participant is not None and f"{args.plot_participant:02d}" not in paths:
        parser.error("Plot participant is not in the selected participants")

    parameters = method_parameters(args)
    per_trial_rows, pairwise_rows, stability_rows = [], [], []
    selected_plot_data = {}
    rng = np.random.default_rng(args.seed)
    for pid, csv_path in paths.items():
        df = pd.read_csv(csv_path, dtype={"PARTICIPANT_ID": "string"})
        necessary = {"TRIAL_INDEX", "FIXATION_X", "FIXATION_Y"}
        missing = sorted(necessary - set(df.columns))
        if missing:
            raise ValueError(f"{csv_path} is missing {missing}")
        trial_index = pd.to_numeric(df["TRIAL_INDEX"], errors="coerce")
        if trial_index.isna().any() or not np.isfinite(trial_index.to_numpy(dtype=float)).all():
            raise ValueError(f"{csv_path} has invalid TRIAL_INDEX")
        if df["TRIAL_INDEX"].nunique() == 0:
            print(f"Skipping participant {pid}: no fixations")
            continue
        df["TRIAL_INDEX"] = trial_index
        df["PARTICIPANT_ID"] = pid
        trials = sorted(df["TRIAL_INDEX"].unique().tolist())
        stability_trials = set()
        if args.stability:
            # Sample only trials suitable for clustering stability comparison.
            # Otherwise random selection may consist solely of singletons.
            eligible_trials = []
            for t, candidate in df.groupby("TRIAL_INDEX", sort=True):
                coords_candidate = candidate[["FIXATION_X", "FIXATION_Y"]].apply(
                    pd.to_numeric, errors="coerce"
                ).to_numpy(dtype=float)
                if int(np.isfinite(coords_candidate).all(axis=1).sum()) >= 2:
                    eligible_trials.append(t)
            count = min(len(eligible_trials), args.stability_trials_per_participant)
            if count:
                stability_trials = set(rng.choice(eligible_trials, size=count, replace=False).tolist())
        print(f"Participant {pid}: {len(trials)} trials, {len(df)} fixations", flush=True)
        for trial, part in df.groupby("TRIAL_INDEX", sort=True):
            part = part.reset_index(drop=True)
            stimulus_series = part.get("TrialTextShown", pd.Series(dtype=object)).dropna()
            stimulus = str(stimulus_series.iloc[0]) if len(stimulus_series) else ""
            predictions = {}
            metrics = {}
            mask_by_method = {}
            for method in METHODS:
                try:
                    labelled, summary = run_method(part, method, parameters[method])
                except Exception as exc:
                    raise RuntimeError(f"Failed: participant={pid}, trial={trial}, method={method}: {exc}") from exc
                mask_by_method[method] = labelled["AOI_STATUS"].ne("invalid").to_numpy(dtype=bool)
                metrics[method] = trial_metrics(labelled, summary)
                predictions[method] = (labelled, summary)
                per_trial_rows.append({
                    "PARTICIPANT_ID": pid,
                    "TRIAL_INDEX": trial,
                    "STIMULUS": stimulus,
                    "CATEGORY": categorize_stimulus(stimulus) if stimulus else "Unknown",
                    "FIXATION_BIN": fixation_bin(len(part)),
                    "METHOD": method,
                    **metrics[method],
                })
            if not all(np.array_equal(mask_by_method[METHODS[0]], mask_by_method[m]) for m in METHODS[1:]):
                raise ValueError(f"Different valid fixation masks in {pid}/{trial}")
            valid = mask_by_method[METHODS[0]]
            for a, b in combinations(METHODS, 2):
                ari = float(adjusted_rand_score(
                    predictions[a][0].loc[valid, "AOI_ID"].to_numpy(dtype=int),
                    predictions[b][0].loc[valid, "AOI_ID"].to_numpy(dtype=int),
                )) if valid.sum() >= 2 else np.nan
                pairwise_rows.append({
                    "PARTICIPANT_ID": pid, "TRIAL_INDEX": trial, "METHOD_A": a, "METHOD_B": b,
                    "N_VALID": int(valid.sum()), "ARI": ari,
                })
            if args.plot_participant is not None and pid == f"{args.plot_participant:02d}" and trial in args.plot_trials:
                selected_plot_data[trial] = (part.copy(deep=True), predictions)

            if args.stability and trial in stability_trials and valid.sum() >= 2:
                coords = part[["FIXATION_X", "FIXATION_Y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                for repeat in range(args.stability_repeats):
                    noisy = part.copy(deep=True)
                    new_coord = coords.copy()
                    new_coord[valid] += rng.normal(0, args.stability_sigma, size=(int(valid.sum()), 2))
                    noisy["FIXATION_X"] = new_coord[:, 0]
                    noisy["FIXATION_Y"] = new_coord[:, 1]
                    for method in METHODS:
                        original_labelled, original_summary = predictions[method]
                        perturbed_labelled, perturbed_summary = run_method(noisy, method, parameters[method])
                        v_orig = original_labelled["AOI_ID"].to_numpy(dtype=int)[valid]
                        v_jitter = perturbed_labelled["AOI_ID"].to_numpy(dtype=int)[valid]
                        stability_rows.append({
                            "PARTICIPANT_ID": pid, "TRIAL_INDEX": trial, "METHOD": method,
                            "REPEAT": repeat + 1, "SIGMA_PX": args.stability_sigma,
                            "ARI_ORIGINAL_VS_JITTER": float(adjusted_rand_score(v_orig, v_jitter)),
                            "ABS_CHANGE_N_AOIS": abs(len(perturbed_summary) - len(original_summary)),
                            "NOISE_STATUS_CHANGE_PERCENT": float(100 * np.mean((v_orig == -1) != (v_jitter == -1))),
                        })

    if not per_trial_rows:
        raise ValueError("No trials with fixations available for analysis")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_trial = pd.DataFrame(per_trial_rows).sort_values(["PARTICIPANT_ID", "TRIAL_INDEX", "METHOD"])
    pairwise = pd.DataFrame(pairwise_rows)
    overall = aggregate(per_trial, ["METHOD"])
    overall.insert(1, "N_PARTICIPANTS", per_trial["PARTICIPANT_ID"].nunique())
    per_participant = aggregate(per_trial, ["PARTICIPANT_ID", "METHOD"])
    by_category = aggregate(per_trial, ["CATEGORY", "METHOD"])
    by_bin = aggregate(per_trial, ["FIXATION_BIN", "METHOD"])
    # Same-trial disagreement: 3 pairwise ARIs plus final AOI counts.
    pair_wide = pairwise.assign(
        PAIR=pairwise["METHOD_A"] + "_vs_" + pairwise["METHOD_B"]
    ).pivot(index=["PARTICIPANT_ID", "TRIAL_INDEX"], columns="PAIR", values="ARI")
    counts_wide = per_trial.pivot(index=["PARTICIPANT_ID", "TRIAL_INDEX"],
                                  columns="METHOD", values="N_AOIS")
    counts_wide.columns = ["N_AOIS_" + x for x in counts_wide.columns]
    disagreements = pair_wide.join(counts_wide)
    disagreements["MIN_PAIRWISE_ARI"] = pair_wide.min(axis=1)
    disagreements = disagreements.join(
        per_trial.loc[per_trial["METHOD"].eq("DBSCAN"),
                      ["PARTICIPANT_ID", "TRIAL_INDEX", "N_FIXATIONS", "STIMULUS", "CATEGORY"]]
        .set_index(["PARTICIPANT_ID", "TRIAL_INDEX"])
    ).reset_index()
    disagreements = disagreements.sort_values(
        ["MIN_PAIRWISE_ARI", "N_FIXATIONS"], ascending=[True, False], na_position="last"
    )
    agreements = []
    for (a, b), group in pairwise.groupby(["METHOD_A", "METHOD_B"]):
        values = group["ARI"].dropna()
        agreements.append({"METHOD_A": a, "METHOD_B": b, "N_TRIALS": int(len(group)),
                           "N_ARI_VALID": int(len(values)), "MEAN_ARI": float(values.mean()) if len(values) else np.nan,
                           "MEDIAN_ARI": float(values.median()) if len(values) else np.nan})
    agreement_summary = pd.DataFrame(agreements)
    tables = {
        "overall_comparison.csv": overall,
        "per_participant_comparison.csv": per_participant,
        "per_trial_comparison.csv": per_trial,
        "by_fixation_count.csv": by_bin,
        "by_stimulus_category.csv": by_category,
        "pairwise_agreement_per_trial.csv": pairwise,
        "pairwise_agreement_summary.csv": agreement_summary,
        "trial_disagreements.csv": disagreements,
    }
    if args.stability:
        stability = pd.DataFrame(stability_rows, columns=[
            "PARTICIPANT_ID", "TRIAL_INDEX", "METHOD", "REPEAT", "SIGMA_PX", "ARI_ORIGINAL_VS_JITTER", "ABS_CHANGE_N_AOIS", "NOISE_STATUS_CHANGE_PERCENT"
        ])
        tables["stability_per_trial.csv"] = stability
        if len(stability):
            stability_summary = stability.groupby("METHOD").agg(
                N_REPETITIONS=("ARI_ORIGINAL_VS_JITTER", "size"),
                MEDIAN_STABILITY_ARI=("ARI_ORIGINAL_VS_JITTER", "median"),
                MEAN_STABILITY_ARI=("ARI_ORIGINAL_VS_JITTER", "mean"),
                MEAN_ABS_CHANGE_N_AOIS=("ABS_CHANGE_N_AOIS", "mean"),
                MEAN_NOISE_STATUS_CHANGE_PERCENT=("NOISE_STATUS_CHANGE_PERCENT", "mean"),
            ).reset_index()
            stability_summary.insert(2, "N_UNIQUE_TRIALS",
                stability[["PARTICIPANT_ID", "TRIAL_INDEX"]].drop_duplicates().shape[0])
            tables["stability_summary.csv"] = stability_summary
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            st = stability_summary.set_index("METHOD").reindex(METHODS)
            axes[0].bar(METHODS, st["MEDIAN_STABILITY_ARI"].to_numpy(dtype=float))
            axes[0].set_ylim(0, 1.05)
            axes[0].set_title("Median ARI after coordinate jitter")
            axes[1].bar(METHODS, st["MEAN_NOISE_STATUS_CHANGE_PERCENT"].to_numpy(dtype=float))
            axes[1].set_title("Fixations changing assigned/noise status [%]")
            for ax in axes:
                ax.grid(axis="y", alpha=0.22)
                ax.set_axisbelow(True)
                ax.tick_params(axis="x", labelrotation=15)
            fig.suptitle(f"Stability under Gaussian jitter (SD={args.stability_sigma:g} px) | sampled trials", fontsize=11)
            fig.savefig(args.out_dir / "stability_comparison.png", dpi=160)
            plt.close(fig)
    gmm_rows = per_trial.loc[per_trial["METHOD"].eq("GMM")]
    gmm_counts = (gmm_rows["GMM_SELECTED_COMPONENTS"].dropna().astype(int)
                  .value_counts().sort_index())
    gmm_distribution = pd.DataFrame({
        "N_COMPONENTS_SELECTED": gmm_counts.index,
        "N_TRIALS": gmm_counts.values,
        "PERCENT_OF_ALL_TRIALS": 100 * gmm_counts.values / len(gmm_rows),
        "PERCENT_OF_FITTED_TRIALS": (
            100 * gmm_counts.values / gmm_counts.sum() if gmm_counts.sum() else np.nan
        ),
    })
    tables["gmm_components_distribution.csv"] = gmm_distribution
    if len(gmm_distribution):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.bar(gmm_distribution["N_COMPONENTS_SELECTED"].astype(str),
               gmm_distribution["N_TRIALS"])
        ax.set_title("GMM: number of components selected by BIC")
        ax.set_xlabel("Number of Gaussian components (before noise filtering)")
        ax.set_ylabel("Number of trials")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        fig.savefig(args.out_dir / "gmm_components_distribution.png", dpi=160)
        plt.close(fig)
    for name, data in tables.items():
        data.to_csv(args.out_dir / name, index=False, float_format="%.6f")
        print(f"Saved {args.out_dir / name}")
    overview_plot(overall, args.out_dir / "overview.png")
    by_bin_plot(by_bin, args.out_dir / "by_fixation_count.png")
    by_category_plot(by_category, args.out_dir / "by_stimulus_category.png")
    agreement_plot(agreement_summary, args.out_dir / "pairwise_agreement.png")
    for trial, (df, predict) in sorted(selected_plot_data.items()):
        path = args.out_dir / "examples" / f"participant_{args.plot_participant:02d}_trial_{int(trial):02d}.png"
        trial_visualization(df, predict, parameters, path, args.offset_x, args.offset_y, args.font_path, args.stimuli_dir)
        print(f"Saved {path}")
    missing_plot = sorted(set(args.plot_trials or []) - set(selected_plot_data))
    if missing_plot:
        print(f"Warning: could not plot trial(s) {missing_plot} for participant {args.plot_participant}")
    metadata = {
        "algorithms": parameters,
        "input_files": [str(path) for path in paths.values()],
        "n_participants": int(per_trial["PARTICIPANT_ID"].nunique()),
        "n_trials": int(len(per_trial) // 3),
        "n_fixations": int(per_trial.loc[per_trial["METHOD"] == "DBSCAN", "N_FIXATIONS"].sum()),
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "stability_settings": {
            "enabled": args.stability,
            "trials_per_participant": args.stability_trials_per_participant,
            "repeats": args.stability_repeats,
            "jitter_sigma_px": args.stability_sigma,
            "seed": args.seed,
        },
        "important_notes": [
            "No ground-truth AOI accuracy is measured.",
            "Silhouette scores exclude unassigned fixations and are not available for one-cluster trials.",
            "ARI measures similarity between clusterings, not accuracy; it includes noise label -1.",
            "GMM BIC is for choosing Gaussian component count within GMM, not across methods.",
            "DBSCAN noise is density-based; Agglomerative/GMM noise is postprocessing of small clusters (and GMM optionally low-confidence assignments).",
            "A 1-cluster partition can be perfectly stable. Stability alone is not correctness.",
            "Displayed trial stimulus is approximate when an original bitmap is unavailable.",
        ],
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    # Human-readable report with definitions and warnings relevant to the thesis.
    report = [
        "# AOI algorithm comparison — summary", "",
        f"Participants analyzed: **{metadata['n_participants']}**  ",
        f"Trials with at least one I-DT fixation: **{metadata['n_trials']}**  ",
        f"I-DT fixations: **{metadata['n_fixations']}**", "",
        "## Configuration", "",
        "| Method | Settings |", "|---|---|",
    ]
    for method in METHODS:
        report.append(f"| {method} | `{json.dumps(parameters[method], ensure_ascii=False)}` |")
    report.extend(["", "## Global metrics", "",
                   "| Method | Mean AOIs/trial | Assigned [%] | One-AOI trials [%] | "
                   "Silhouette eligible [%] | Median silhouette* |",
                   "|---|---:|---:|---:|---:|---:|"])
    for _, entry in overall.set_index("METHOD").reindex(METHODS).reset_index().iterrows():
        def fmt(x, digits=2):
            return f"{float(x):.{digits}f}" if pd.notna(x) else "N/A"
        report.append(f"| {entry['METHOD']} | {fmt(entry['MEAN_AOIS'])} | "
                      f"{fmt(entry['WEIGHTED_COVERAGE_PERCENT'])} | "
                      f"{fmt(entry['PERCENT_ONE_AOI'])} | "
                      f"{fmt(entry['PERCENT_SILHOUETTE_ELIGIBLE'])} | "
                      f"{fmt(entry['MEDIAN_SILHOUETTE_ELIGIBLE_ONLY'], 3)} |")
    report.extend(["", "*Silhouette is computed for assigned fixations only and only "
                   "when at least two and fewer than N clusters exist. It is therefore "
                   "not directly comparable without the coverage and eligibility rates.*", "",
                   "## Interpretation safeguards", "",
                   "- All metrics here describe clustering behavior; **none measures ground-truth AOI accuracy**.",
                   "- DBSCAN's noise is density-based, whereas Agglomerative and GMM reject "
                   "small clusters after fitting; lower noise alone is not superiority.",
                   "- ARI measures agreement between algorithms (including noise -1), not accuracy.",
                   "- GMM selects its Gaussian component count by BIC only within the tested GMM models. "
                   "BIC scores cannot be used to rank DBSCAN or Agglomerative.",
                   "- Trial counts include only trials present in saved fixation CSVs; "
                   "trials with no I-DT fixations cannot be recovered from these inputs.",
                   "- Silhouette and spatial compactness are internal measures; small/tight "
                   "clusters may not coincide with actual stimulus AOIs.",
                   "- Stability under jitter quantifies robustness, not correctness; even one "
                   "incorrect cluster can appear perfectly stable.", "",
                   "## Files to inspect", "",
                   "- `overview.png`: global descriptive metrics.",
                   "- `by_fixation_count.png`: behavior for short and long trials.",
                   "- `by_stimulus_category.png`: behavior by stimulus type.",
                   "- `pairwise_agreement.png`: pairwise agreement (not accuracy).",
                   "- `trial_disagreements.csv`: lowest pairwise agreement trials to review.",
                   "- `gmm_components_distribution.png`: GMM BIC component selection.",
                   "- `stability_comparison.png`: present only with `--stability`." , ""])
    (args.out_dir / "COMPARISON_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved {args.out_dir / 'COMPARISON_REPORT.md'}")
    print("\nSUMMARY (descriptive; not accuracy):")
    print(overall[["METHOD", "N_TRIALS", "MEAN_AOIS", "WEIGHTED_COVERAGE_PERCENT", "PERCENT_LARGEST_GE_80", "PERCENT_SILHOUETTE_ELIGIBLE", "MEDIAN_SILHOUETTE_ELIGIBLE_ONLY"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nFinished. Outputs:", args.out_dir)


if __name__ == "__main__":
    main()
