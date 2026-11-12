"""DBSCAN AOI parameter-grid sensitivity across participants and trials.

Run from the project root, after I-DT has saved output/XX/XX_fixations.csv.
Every setting is evaluated independently within each participant/trial using
src.aoi_detection.detect_aois_dbscan. This script does NOT change I-DT,
DBSCAN, pipeline.py, or the input CSV files.

Spatial fixation clusters are NOT verified character-level AOIs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
import sys

# This script lives in tests/, while src/, visuals/ and config.py
# live one directory above it. Support direct execution from PyCharm:
#     python tests/dbscan_parameter_grid.py ...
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
from sklearn.metrics import adjusted_rand_score

from src.aoi_detection import detect_aois_dbscan

DEFAULT_EPS = (15.0, 20.0, 25.0)
DEFAULT_MIN_SAMPLES = (2, 3, 4, 5)


def validate_grid(eps_values, min_samples_values):
    try:
        eps = sorted(float(value) for value in eps_values)
    except (ValueError, TypeError) as exc:
        raise ValueError("--eps values must be positive finite numbers") from exc
    if not eps or any(not math.isfinite(value) or value <= 0 for value in eps):
        raise ValueError("--eps values must be positive finite numbers")
    if len(set(eps)) != len(eps):
        raise ValueError("--eps values must not repeat")
    minimums = []
    for value in min_samples_values:
        if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
            raise ValueError("--min-samples values must be positive integers")
        try:
            integer = int(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("--min-samples values must be positive integers") from exc
        if integer < 1 or str(value).strip() not in (str(integer), f"{integer}.0"):
            raise ValueError("--min-samples values must be positive integers")
        minimums.append(integer)
    if not minimums or len(set(minimums)) != len(minimums):
        raise ValueError("--min-samples values must be nonempty and unique")
    return eps, sorted(minimums)


def discover_fixation_files(root: Path, participants: list[int] | None = None):
    """Locate output/XX/XX_fixations.csv without picking up AOI output CSVs."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    discovered = {}
    files = list(root.glob("*/*_fixations.csv")) + list(root.glob("*_fixations.csv"))
    for path in sorted(files):
        match = re.fullmatch(r"(\d+)_fixations\.csv", path.name)
        if not match:
            continue
        participant_number = int(match.group(1))
        if path.parent != root and (not path.parent.name.isdigit() or int(path.parent.name) != participant_number):
            continue
        if participant_number in discovered:
            raise ValueError(f"Duplicate fixation files for participant {participant_number}: {discovered[participant_number]} and {path}")
        discovered[participant_number] = path

    if participants is not None:
        missing = sorted(set(participants) - set(discovered))
        if missing:
            raise FileNotFoundError(f"No I-DT fixation CSV for participant(s): {missing} in {root}")
        discovered = {pid: discovered[pid] for pid in sorted(set(participants))}
    if not discovered:
        raise FileNotFoundError(f"No participant fixation CSVs found in {root} (expected XX/XX_fixations.csv)")
    return discovered


def load_participant_fixations(path: Path, participant: int, trials: list[int] | None = None):
    df = pd.read_csv(path, dtype={"PARTICIPANT_ID": "string"})
    needed = {"TRIAL_INDEX", "FIXATION_X", "FIXATION_Y"}
    if missing := sorted(needed - set(df.columns)):
        raise ValueError(f"{path}: missing columns {missing}")
    if "PARTICIPANT_ID" in df.columns:
        pids = df["PARTICIPANT_ID"].dropna().astype(str).str.strip()
        if not pids.empty:
            if not pids.str.fullmatch(r"\d+").all() or not pids.map(int).eq(participant).all():
                raise ValueError(f"{path}: PARTICIPANT_ID does not match participant {participant:02d}")
    if df["TRIAL_INDEX"].isna().any():
        raise ValueError(f"{path}: TRIAL_INDEX has missing values")
    numeric_trials = pd.to_numeric(df["TRIAL_INDEX"], errors="coerce")
    if numeric_trials.isna().any() or not np.isfinite(numeric_trials.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: TRIAL_INDEX must contain numeric finite values")
    df["TRIAL_INDEX"] = numeric_trials
    if trials is not None:
        df = df.loc[df["TRIAL_INDEX"].isin(trials)].copy()
    if df.empty:
        return df
    # Canonical participant ID in all output, even when original I-DT CSV
    # does not carry the participant's name.
    df["PARTICIPANT_ID"] = f"{participant:02d}"
    return df


def _finite_mean(values):
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    return float(series.mean()) if len(series) else float("nan")


def _finite_median(values):
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    return float(series.median()) if len(series) else float("nan")


def analyze_trial_grid(trial_df: pd.DataFrame, eps_values=DEFAULT_EPS,
                       min_samples_values=DEFAULT_MIN_SAMPLES):
    """Return 12 per-trial metric rows (by default), retaining no full label CSV.

    Returns (metrics_df, labels_by_setting). labels_by_setting is available
    for optional visualization and ARI calculation; labels are positional.
    """
    eps, mins = validate_grid(eps_values, min_samples_values)
    if trial_df.empty:
        raise ValueError("Cannot analyze an empty trial")
    if trial_df["TRIAL_INDEX"].nunique(dropna=False) != 1 or trial_df["PARTICIPANT_ID"].nunique(dropna=False) != 1:
        raise ValueError("analyze_trial_grid expects exactly one participant and trial")
    pid = str(trial_df["PARTICIPANT_ID"].iloc[0])
    trial = trial_df["TRIAL_INDEX"].iloc[0]
    rows = []
    labels_by_setting = {}

    for m in mins:
        for e in eps:
            labelled, summary = detect_aois_dbscan(trial_df, eps_px=e, min_samples=m)
            status = labelled["AOI_STATUS"]
            valid = status.ne("invalid").to_numpy(dtype=bool)
            labels = labelled["AOI_ID"].to_numpy(dtype=int)
            n_valid = int(valid.sum())
            n_noise = int(status.eq("noise").sum())
            n_clustered = int(status.eq("cluster").sum())
            counts = labelled.loc[status.eq("cluster")].groupby("AOI_ID").size()
            largest = int(counts.max()) if len(counts) else 0
            n_aois = int(len(summary))
            labels_by_setting[(e, m)] = (labels, valid)
            rows.append({
                "PARTICIPANT_ID": pid,
                "TRIAL_INDEX": trial,
                "EPS_PX": e,
                "MIN_SAMPLES": m,
                "N_FIXATIONS": int(len(labelled)),
                "N_VALID_FIXATIONS": n_valid,
                "N_INVALID_FIXATIONS": int(len(labelled) - n_valid),
                "N_AOIS": n_aois,
                "N_CLUSTERED_FIXATIONS": n_clustered,
                "N_NOISE_FIXATIONS": n_noise,
                "NOISE_PERCENT_VALID": 100 * n_noise / n_valid if n_valid else np.nan,
                "LARGEST_CLUSTER_N": largest,
                "LARGEST_CLUSTER_PERCENT_VALID": 100 * largest / n_valid if n_valid else np.nan,
                "MEDIAN_CLUSTER_SIZE": float(counts.median()) if len(counts) else np.nan,
                "ARI_VS_PREVIOUS_EPS": np.nan,
                "ARI_VS_PREVIOUS_MIN_SAMPLES": np.nan,
            })

    metrics = pd.DataFrame(rows)
    for i, e in enumerate(eps):
        for j, m in enumerate(mins):
            idx = metrics.index[(metrics["EPS_PX"].eq(e)) & (metrics["MIN_SAMPLES"].eq(m))][0]
            labels, valid = labels_by_setting[(e, m)]
            if valid.sum() < 2:
                continue
            if i > 0:
                prev_labels, _ = labels_by_setting[(eps[i - 1], m)]
                metrics.at[idx, "ARI_VS_PREVIOUS_EPS"] = adjusted_rand_score(prev_labels[valid], labels[valid])
            if j > 0:
                prev_labels, _ = labels_by_setting[(e, mins[j - 1])]
                metrics.at[idx, "ARI_VS_PREVIOUS_MIN_SAMPLES"] = adjusted_rand_score(prev_labels[valid], labels[valid])
    return metrics, labels_by_setting


def aggregate_parameter_metrics(per_trial: pd.DataFrame):
    """Participant-balanced summaries in addition to pooled weighted metrics."""
    if per_trial.empty:
        raise ValueError("No per-trial metrics to aggregate")
    per_participant = []
    for (pid, e, m), group in per_trial.groupby(["PARTICIPANT_ID", "EPS_PX", "MIN_SAMPLES"], sort=True):
        valid = int(group["N_VALID_FIXATIONS"].sum())
        noise = int(group["N_NOISE_FIXATIONS"].sum())
        per_participant.append({
            "PARTICIPANT_ID": pid,
            "EPS_PX": e,
            "MIN_SAMPLES": m,
            "N_TRIALS": len(group),
            "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
            "N_VALID_FIXATIONS": valid,
            "N_NOISE_FIXATIONS": noise,
            "TOTAL_AOIS": int(group["N_AOIS"].sum()),
            "MEAN_AOIS_PER_TRIAL": float(group["N_AOIS"].mean()),
            "MEDIAN_AOIS_PER_TRIAL": float(group["N_AOIS"].median()),
            "WEIGHTED_NOISE_PERCENT": 100 * noise / valid if valid else np.nan,
            "MEDIAN_LARGEST_CLUSTER_PERCENT": _finite_median(group["LARGEST_CLUSTER_PERCENT_VALID"]),
            "SINGLE_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(1).mean(),
            "NO_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(0).mean(),
            "MEDIAN_ARI_VS_PREVIOUS_EPS": _finite_median(group["ARI_VS_PREVIOUS_EPS"]),
            "MEDIAN_ARI_VS_PREVIOUS_MIN_SAMPLES": _finite_median(group["ARI_VS_PREVIOUS_MIN_SAMPLES"]),
        })
    participants_df = pd.DataFrame(per_participant).sort_values(
        ["PARTICIPANT_ID", "MIN_SAMPLES", "EPS_PX"]
    ).reset_index(drop=True)

    global_rows = []
    for (e, m), group in per_trial.groupby(["EPS_PX", "MIN_SAMPLES"], sort=True):
        pgroup = participants_df.loc[participants_df["EPS_PX"].eq(e) & participants_df["MIN_SAMPLES"].eq(m)]
        valid = int(group["N_VALID_FIXATIONS"].sum())
        noise = int(group["N_NOISE_FIXATIONS"].sum())
        global_rows.append({
            "EPS_PX": e,
            "MIN_SAMPLES": m,
            "N_PARTICIPANTS": int(group["PARTICIPANT_ID"].nunique()),
            "N_TRIALS": int(len(group)),
            "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
            "N_VALID_FIXATIONS": valid,
            "N_NOISE_FIXATIONS": noise,
            "TOTAL_AOIS": int(group["N_AOIS"].sum()),
            "MEAN_AOIS_PER_TRIAL": float(group["N_AOIS"].mean()),
            "MEDIAN_AOIS_PER_TRIAL": float(group["N_AOIS"].median()),
            "WEIGHTED_NOISE_PERCENT": 100 * noise / valid if valid else np.nan,
            "MEAN_PARTICIPANT_NOISE_PERCENT": _finite_mean(pgroup["WEIGHTED_NOISE_PERCENT"]),
            "MEDIAN_LARGEST_CLUSTER_PERCENT": _finite_median(group["LARGEST_CLUSTER_PERCENT_VALID"]),
            "MEAN_PARTICIPANT_MEDIAN_LARGEST_CLUSTER_PERCENT": _finite_mean(pgroup["MEDIAN_LARGEST_CLUSTER_PERCENT"]),
            "SINGLE_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(1).mean(),
            "NO_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(0).mean(),
            "MEDIAN_ARI_VS_PREVIOUS_EPS": _finite_median(group["ARI_VS_PREVIOUS_EPS"]),
            "MEDIAN_ARI_VS_PREVIOUS_MIN_SAMPLES": _finite_median(group["ARI_VS_PREVIOUS_MIN_SAMPLES"]),
        })
    overall_df = pd.DataFrame(global_rows).sort_values(["MIN_SAMPLES", "EPS_PX"]).reset_index(drop=True)
    return participants_df, overall_df


def plot_overall_heatmaps(overall: pd.DataFrame, path: Path):
    eps = sorted(overall["EPS_PX"].unique())
    mins = sorted(overall["MIN_SAMPLES"].unique())
    measures = [
        ("MEDIAN_AOIS_PER_TRIAL", "Median AOIs per trial", "viridis", "{:.1f}"),
        ("MEAN_PARTICIPANT_NOISE_PERCENT", "Mean participant noise [%]", "magma_r", "{:.1f}"),
        ("MEDIAN_LARGEST_CLUSTER_PERCENT", "Median largest-cluster share [%]", "plasma", "{:.1f}"),
        ("SINGLE_AOI_TRIAL_PERCENT", "Trials with exactly 1 AOI [%]", "cividis", "{:.1f}"),
        ("MEDIAN_ARI_VS_PREVIOUS_EPS", "Median ARI vs previous eps", "viridis", "{:.2f}"),
        ("MEDIAN_ARI_VS_PREVIOUS_MIN_SAMPLES", "Median ARI vs previous min_samples", "viridis", "{:.2f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), layout="constrained")
    for ax, (name, title, palette, number_format) in zip(axes.flat, measures):
        pivot = overall.pivot(index="MIN_SAMPLES", columns="EPS_PX", values=name).reindex(index=mins, columns=eps)
        matrix = pivot.to_numpy(dtype=float)
        masked = np.ma.masked_invalid(matrix)
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#e6e6e6")
        im = ax.imshow(masked, aspect="auto", cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("eps [px]")
        ax.set_ylabel("min_samples")
        ax.set_xticks(range(len(eps)), [f"{value:g}" for value in eps])
        ax.set_yticks(range(len(mins)), [str(value) for value in mins])
        for row in range(len(mins)):
            for col in range(len(eps)):
                val = matrix[row, col]
                label = number_format.format(val) if np.isfinite(val) else "N/A"
                if np.isfinite(val):
                    red, green, blue, _ = im.cmap(im.norm(val))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    text_color = "black" if luminance > 0.58 else "white"
                else:
                    text_color = "black"
                ax.text(col, row, label, ha="center", va="center", fontsize=10, color=text_color)
        fig.colorbar(im, ax=ax, shrink=0.8)
    n_part = int(overall["N_PARTICIPANTS"].iloc[0])
    n_trials = int(overall["N_TRIALS"].iloc[0])
    fig.suptitle(f"DBSCAN AOI parameter sensitivity | {n_part} participants, {n_trials} trials | I-DT fixation centres", fontsize=14)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def plot_trial_parameter_grid(trial_df: pd.DataFrame, eps_values, min_samples_values,
                              width: int, height: int, out_path: Path,
                              offset_x=0, offset_y=0, stimuli_dir="stimuli_examples", font_path=None):
    """Optional diagnostic plot: one panel per (min_samples, eps) pair."""
    from visuals.visualize_aoi import make_background
    eps, mins = validate_grid(eps_values, min_samples_values)
    pid = str(trial_df["PARTICIPANT_ID"].iloc[0])
    trial = trial_df["TRIAL_INDEX"].iloc[0]
    if "TrialTextShown" in trial_df and trial_df["TrialTextShown"].notna().any():
        stimulus = str(trial_df.loc[trial_df["TrialTextShown"].notna(), "TrialTextShown"].iloc[0])
    else:
        stimulus = ""

    if stimulus:
        image, bbox, desc = make_background(stimulus, width, height, stimuli_dir, font_path, offset_x, offset_y)
    else:
        from PIL import Image
        image, bbox, desc = Image.new("RGB", (width, height), (207, 207, 207)), None, "no stimulus available"

    xvals = pd.to_numeric(trial_df["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    yvals = pd.to_numeric(trial_df["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    xs = xvals[np.isfinite(xvals)].tolist()
    ys = yvals[np.isfinite(yvals)].tolist()
    if bbox is not None:
        xs.extend([bbox[0], bbox[2]])
        ys.extend([bbox[1], bbox[3]])
    if xs and ys:
        xlim = max(0, min(xs) - 95), min(width, max(xs) + 95)
        ylim = min(height, max(ys) + 70), max(0, min(ys) - 70)
    else:
        xlim, ylim = (0, width), (height, 0)

    fig, axes = plt.subplots(len(mins), len(eps), figsize=(5.7 * len(eps), 3.35 * len(mins)),
                             squeeze=False, layout="constrained")
    cmap = plt.get_cmap("tab20")
    for j, m in enumerate(mins):
        for i, e in enumerate(eps):
            ax = axes[j, i]
            labelled, summary = detect_aois_dbscan(trial_df, eps_px=e, min_samples=m)
            ax.imshow(image, extent=(0, width, height, 0), origin="upper", zorder=0)
            if bbox:
                x0, y0, x1, y1 = bbox
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                       edgecolor="crimson", linestyle="--", linewidth=1, zorder=1))
            for aoi_id, group in labelled.loc[labelled["AOI_ID"].ge(0)].groupby("AOI_ID"):
                color = cmap(int(aoi_id) % 20)
                ax.scatter(group["FIXATION_X"], group["FIXATION_Y"], s=22, color=color,
                           alpha=0.85, edgecolors="white", linewidths=0.25, zorder=3)
            noise = labelled.loc[labelled["AOI_STATUS"].eq("noise")]
            if not noise.empty:
                ax.scatter(noise["FIXATION_X"], noise["FIXATION_Y"], color="dimgray",
                           marker="x", s=27, linewidths=0.8, zorder=3)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(False)
            valid = int(labelled["AOI_STATUS"].ne("invalid").sum())
            noise_n = len(noise)
            ax.set_title(f"eps={e:g} | min_samples={m} | AOIs={len(summary)} | noise={noise_n}/{valid}", fontsize=10)
            ax.set_xlabel("X [px]")
            if i == 0:
                ax.set_ylabel("Y [px]")
    fig.suptitle(f"Participant {pid} | Trial {trial} | {stimulus}\n{desc} | Reconstructed image is approximate", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=145, facecolor="white")
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="DBSCAN AOI 3x4 parameter sensitivity across I-DT participants/trials")
    parser.add_argument("--input-dir", default="output", help="Root containing output/XX/XX_fixations.csv")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--all-participants", action="store_true", help="Analyze every available participant (default)")
    choices.add_argument("--participants", nargs="+", type=int, help="Only these participant IDs, e.g. 1 2 3")
    parser.add_argument("--trials", nargs="+", type=int, help="Restrict analysis to these trial indexes; default all")
    parser.add_argument("--eps", nargs="+", type=float, default=list(DEFAULT_EPS), help="eps values [px] (default 15 20 25)")
    parser.add_argument("--min-samples", nargs="+", type=int, default=list(DEFAULT_MIN_SAMPLES), help="min_samples values (default 2 3 4 5)")
    parser.add_argument("--out-dir", default="results/parameter_grids/dbscan", help="Directory for result CSVs and PNGs")
    parser.add_argument("--plot-participant", type=int, help="Participant to plot (plots are optional)")
    parser.add_argument("--plot-trials", nargs="+", type=int, help="Trial indexes to plot for --plot-participant")
    parser.add_argument("--offset-x", type=float, default=0.0, help="Reconstructed stimulus offset X (plot only)")
    parser.add_argument("--offset-y", type=float, default=0.0, help="Reconstructed stimulus offset Y (plot only)")
    parser.add_argument("--stimuli-dir", default="stimuli_examples")
    parser.add_argument("--font-path", default=None)
    args = parser.parse_args(argv)

    try:
        eps, mins = validate_grid(args.eps, args.min_samples)
        if args.plot_trials and args.plot_participant is None:
            raise ValueError("--plot-trials requires --plot-participant")
        if args.plot_participant is not None and not args.plot_trials:
            raise ValueError("--plot-participant requires --plot-trials")
        if args.participants and args.plot_participant is not None and args.plot_participant not in args.participants:
            raise ValueError("The plot participant must be included in --participants")
        files = discover_fixation_files(Path(args.input_dir), args.participants)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        participants_with_data = []
        requested_plot_data = {}

        for participant, csv_path in files.items():
            df = load_participant_fixations(csv_path, participant, args.trials)
            if df.empty:
                print(f"Skipping participant {participant:02d}: no matching trials")
                continue
            n_trials = df["TRIAL_INDEX"].nunique()
            print(f"Analyzing participant {participant:02d}: {n_trials} trials, {len(df)} fixations, {len(eps) * len(mins)} settings per trial", flush=True)
            participants_with_data.append(participant)
            for trial, trial_df in df.groupby("TRIAL_INDEX", sort=True):
                trial_metrics, _ = analyze_trial_grid(trial_df, eps, mins)
                rows.append(trial_metrics)
                if participant == args.plot_participant and args.plot_trials and trial in args.plot_trials:
                    requested_plot_data[trial] = trial_df.copy(deep=True)

        if not rows:
            raise ValueError("No trials found in the specified participant files / filters")
        per_trial = pd.concat(rows, ignore_index=True)
        per_trial = per_trial.sort_values(["PARTICIPANT_ID", "TRIAL_INDEX", "MIN_SAMPLES", "EPS_PX"]).reset_index(drop=True)
        per_participant, overall = aggregate_parameter_metrics(per_trial)
        files_out = (
            ("per_trial_parameter_metrics.csv", per_trial),
            ("per_participant_parameter_metrics.csv", per_participant),
            ("overall_parameter_metrics.csv", overall),
        )
        for name, df in files_out:
            target = out_dir / name
            df.to_csv(target, index=False, float_format="%.6f")
            print(f"Saved: {target}")

        png = plot_overall_heatmaps(overall, out_dir / "parameter_grid_overview.png")
        print(f"Saved: {png}")

        if args.plot_participant is not None:
            missing_trials = sorted(set(args.plot_trials) - set(requested_plot_data))
            if missing_trials:
                print(f"Warning: No plots generated for missing trial(s): {missing_trials}")
            from config import SCREEN_WIDTH, SCREEN_HEIGHT
            for trial, trial_df in sorted(requested_plot_data.items()):
                png = out_dir / "plots" / f"participant_{args.plot_participant:02d}_trial_{int(trial):02d}_grid.png"
                plot_trial_parameter_grid(trial_df, eps, mins, int(SCREEN_WIDTH), int(SCREEN_HEIGHT), png,
                                          args.offset_x, args.offset_y, args.stimuli_dir, args.font_path)
                print(f"Saved: {png}")

        metadata = {
            "parameters": {"eps_px": eps, "min_samples": mins},
            "participant_ids_with_trials": [f"{p:02d}" for p in participants_with_data],
            "input_files": [str(files[p]) for p in participants_with_data],
            "trials_filter": args.trials,
            "n_participants": len(participants_with_data),
            "n_trials": int(len(per_trial) // (len(eps) * len(mins))),
            "n_settings": len(eps) * len(mins),
            "libraries": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
            "notes": "DBSCAN clusters I-DT fixation centers separately per participant and trial; noise fraction uses valid coordinates. ARI compares consecutive values along a single axis, including noise. One cluster can be trivial and stable. Reconstructed text affects only optional PNGs.",
        }
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nOverall parameter grid (all included participants/trials):")
        print(overall[["EPS_PX", "MIN_SAMPLES", "N_PARTICIPANTS", "N_TRIALS", "MEDIAN_AOIS_PER_TRIAL", "MEAN_PARTICIPANT_NOISE_PERCENT", "MEDIAN_LARGEST_CLUSTER_PERCENT", "SINGLE_AOI_TRIAL_PERCENT"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        return per_trial, per_participant, overall
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
