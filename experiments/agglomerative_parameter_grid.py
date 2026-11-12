"""Compare Agglomerative AOI thresholds and linkages without overwriting pipeline outputs.

Run from the PROJECT ROOT:
    python tests/agglomerative_parameter_grid.py --participants 1 --plot-participant 1 --plot-trials 57 58 83 --offset-y 40
    python tests/agglomerative_parameter_grid.py --all-participants --plot-participant 1 --plot-trials 57 58 83 --offset-y 40

Requires output/XX/XX_fixations.csv produced previously by the I-DT pipeline.
Each setting uses the existing src.aoi.agglomerative detector separately per trial.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# Allow direct execution from PyCharm with tests/ as script directory.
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

from src.aoi.agglomerative import detect_aois_agglomerative, LINKAGE_OPTIONS
from config import SCREEN_HEIGHT, SCREEN_WIDTH

DEFAULT_THRESHOLDS = (20., 30., 40., 50., 60., 80.)
DEFAULT_LINKAGES = ("complete", "average")


def get_fixation_files(root: Path, participants: list[int] | None) -> dict[int, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"No input directory: {root}")
    found: dict[int, Path] = {}
    for path in sorted(root.glob("[0-9][0-9]/[0-9][0-9]_fixations.csv")):
        if path.parent.name != path.stem.split("_")[0]:
            continue
        n = int(path.parent.name)
        if n in found:
            raise ValueError(f"Duplicate participant {n}: {found[n]} / {path}")
        found[n] = path
    if participants is not None:
        missing = sorted(set(participants) - set(found))
        if missing:
            raise FileNotFoundError(f"Missing I-DT CSV for participant(s) {missing} in {root}")
        found = {n: found[n] for n in sorted(set(participants))}
    if not found:
        raise FileNotFoundError(f"No output/XX/XX_fixations.csv files found in {root}")
    return found


def load_fixations(path: Path, participant: int, trial_filter: list[int] | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"PARTICIPANT_ID": "string"})
    required = {"TRIAL_INDEX", "FIXATION_X", "FIXATION_Y"}
    if missing := sorted(required - set(df.columns)):
        raise ValueError(f"{path}: missing columns {missing}")
    if "PARTICIPANT_ID" in df.columns:
        present = df["PARTICIPANT_ID"].dropna().astype(str).str.strip()
        if not present.empty and (
            not present.str.fullmatch(r"\d+").all()
            or not present.map(int).eq(participant).all()
        ):
            raise ValueError(f"{path}: inconsistent PARTICIPANT_ID")
    ids = pd.to_numeric(df["TRIAL_INDEX"], errors="coerce")
    if ids.isna().any() or not np.isfinite(ids.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: invalid TRIAL_INDEX")
    df["TRIAL_INDEX"] = ids
    if trial_filter is not None:
        df = df.loc[df["TRIAL_INDEX"].isin(trial_filter)].copy()
    df["PARTICIPANT_ID"] = f"{participant:02d}"
    return df


def finite_median(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def trial_grid(trial_df: pd.DataFrame, thresholds: list[float], linkages: list[str], min_size: int):
    """Return a per-setting table and labels; all comparisons use identical fixation rows."""
    rows: list[dict] = []
    results: dict[tuple[str, float], tuple[pd.DataFrame, pd.DataFrame]] = {}
    participant = str(trial_df["PARTICIPANT_ID"].iloc[0])
    trial = trial_df["TRIAL_INDEX"].iloc[0]

    for linkage in linkages:
        previous_labels = None
        previous_valid = None
        for threshold in thresholds:
            labelled, summary = detect_aois_agglomerative(
                trial_df,
                distance_threshold_px=threshold,
                linkage=linkage,
                min_cluster_size=min_size,
            )
            results[(linkage, threshold)] = (labelled, summary)
            statuses = labelled["AOI_STATUS"]
            valid = statuses.ne("invalid").to_numpy(dtype=bool)
            labels = labelled["AOI_ID"].to_numpy(dtype=int)
            count_valid = int(valid.sum())
            count_noise = int(statuses.eq("noise").sum())
            counts = labelled.loc[statuses.eq("cluster")].groupby("AOI_ID").size()
            ari = float("nan")
            if previous_labels is not None and count_valid >= 2:
                common_valid = valid & previous_valid
                if common_valid.sum() >= 2:
                    ari = float(adjusted_rand_score(
                        previous_labels[common_valid], labels[common_valid]
                    ))
            rows.append({
                "PARTICIPANT_ID": participant,
                "TRIAL_INDEX": trial,
                "LINKAGE": linkage,
                "DISTANCE_THRESHOLD_PX": threshold,
                "MIN_CLUSTER_SIZE": min_size,
                "N_FIXATIONS": len(labelled),
                "N_VALID_FIXATIONS": count_valid,
                "N_INVALID_FIXATIONS": len(labelled) - count_valid,
                "N_AOIS": len(summary),
                "N_CLUSTERED_FIXATIONS": int(statuses.eq("cluster").sum()),
                "N_NOISE_FIXATIONS": count_noise,
                "NOISE_PERCENT_VALID": 100 * count_noise / count_valid if count_valid else np.nan,
                "LARGEST_CLUSTER_N": int(counts.max()) if len(counts) else 0,
                "LARGEST_CLUSTER_PERCENT_VALID": (
                    100 * counts.max() / count_valid if len(counts) and count_valid else 0.0
                ),
                "MEDIAN_CLUSTER_SIZE": float(counts.median()) if len(counts) else np.nan,
                "ARI_VS_PREVIOUS_THRESHOLD": ari,
            })
            previous_labels = labels
            previous_valid = valid
    return pd.DataFrame(rows), results


def aggregate_metrics(per_trial: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant_rows = []
    keys = ["PARTICIPANT_ID", "LINKAGE", "DISTANCE_THRESHOLD_PX", "MIN_CLUSTER_SIZE"]
    for group_key, group in per_trial.groupby(keys, sort=True):
        valid = int(group["N_VALID_FIXATIONS"].sum())
        noise = int(group["N_NOISE_FIXATIONS"].sum())
        participant_rows.append({
            **dict(zip(keys, group_key)),
            "N_TRIALS": len(group),
            "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
            "N_VALID_FIXATIONS": valid,
            "N_NOISE_FIXATIONS": noise,
            "TOTAL_AOIS": int(group["N_AOIS"].sum()),
            "MEAN_AOIS_PER_TRIAL": float(group["N_AOIS"].mean()),
            "MEDIAN_AOIS_PER_TRIAL": float(group["N_AOIS"].median()),
            "WEIGHTED_NOISE_PERCENT": 100 * noise / valid if valid else np.nan,
            "NO_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(0).mean(),
            "SINGLE_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(1).mean(),
            "MEDIAN_LARGEST_CLUSTER_PERCENT": finite_median(group["LARGEST_CLUSTER_PERCENT_VALID"]),
            "MEDIAN_ARI_VS_PREVIOUS_THRESHOLD": finite_median(group["ARI_VS_PREVIOUS_THRESHOLD"]),
        })
    by_participant = pd.DataFrame(participant_rows).sort_values(keys).reset_index(drop=True)

    overall_rows = []
    for (linkage, threshold, min_size), group in per_trial.groupby(
        ["LINKAGE", "DISTANCE_THRESHOLD_PX", "MIN_CLUSTER_SIZE"], sort=True
    ):
        subset = by_participant.loc[
            (by_participant["LINKAGE"] == linkage)
            & (by_participant["DISTANCE_THRESHOLD_PX"] == threshold)
            & (by_participant["MIN_CLUSTER_SIZE"] == min_size)
        ]
        valid = int(group["N_VALID_FIXATIONS"].sum())
        noise = int(group["N_NOISE_FIXATIONS"].sum())
        overall_rows.append({
            "LINKAGE": linkage,
            "DISTANCE_THRESHOLD_PX": threshold,
            "MIN_CLUSTER_SIZE": min_size,
            "N_PARTICIPANTS": int(group["PARTICIPANT_ID"].nunique()),
            "N_TRIALS": len(group),
            "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
            "N_VALID_FIXATIONS": valid,
            "TOTAL_AOIS": int(group["N_AOIS"].sum()),
            "MEAN_AOIS_PER_TRIAL": float(group["N_AOIS"].mean()),
            "MEDIAN_AOIS_PER_TRIAL": float(group["N_AOIS"].median()),
            "WEIGHTED_NOISE_PERCENT": 100 * noise / valid if valid else np.nan,
            "MEAN_PARTICIPANT_NOISE_PERCENT": float(subset["WEIGHTED_NOISE_PERCENT"].mean()),
            "NO_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(0).mean(),
            "SINGLE_AOI_TRIAL_PERCENT": 100 * group["N_AOIS"].eq(1).mean(),
            "MEDIAN_LARGEST_CLUSTER_PERCENT": finite_median(group["LARGEST_CLUSTER_PERCENT_VALID"]),
            "MEDIAN_ARI_VS_PREVIOUS_THRESHOLD": finite_median(group["ARI_VS_PREVIOUS_THRESHOLD"]),
        })
    return by_participant, pd.DataFrame(overall_rows).sort_values(
        ["LINKAGE", "DISTANCE_THRESHOLD_PX"]
    ).reset_index(drop=True)


def plot_overview(overall: pd.DataFrame, out: Path) -> None:
    fields = [
        ("MEAN_AOIS_PER_TRIAL", "Mean AOIs per trial"),
        ("WEIGHTED_NOISE_PERCENT", "Noise among valid fixations [%]"),
        ("NO_AOI_TRIAL_PERCENT", "Trials without AOI [%]"),
        ("MEDIAN_ARI_VS_PREVIOUS_THRESHOLD", "ARI vs preceding threshold"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, (field, title) in zip(axes.flat, fields):
        for linkage, group in overall.groupby("LINKAGE", sort=True):
            group = group.sort_values("DISTANCE_THRESHOLD_PX")
            ax.plot(group["DISTANCE_THRESHOLD_PX"], group[field], "o-", label=linkage)
        ax.set_xlabel("Distance threshold [px]")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.suptitle("Agglomerative AOI sensitivity: aggregate metrics", fontsize=15)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_trial_comparison(trial_df: pd.DataFrame, thresholds: list[float],
                          linkages: list[str], min_size: int, out: Path,
                          offset_x: float, offset_y: float, stimuli_dir: str,
                          font_path: str | None) -> None:
    # Reuse the exact approximate stimulus rendering already used in AOI figures.
    from visuals.visualize_aoi import make_background

    first = trial_df.iloc[0]
    trial = int(first["TRIAL_INDEX"])
    pid = str(first["PARTICIPANT_ID"])
    stimulus_values = trial_df["TrialTextShown"].dropna() if "TrialTextShown" in trial_df else pd.Series(dtype=object)
    stimulus = str(stimulus_values.iloc[0]) if len(stimulus_values) else f"Trial {trial}"
    image, bbox, source = make_background(
        stimulus, int(SCREEN_WIDTH), int(SCREEN_HEIGHT), stimuli_dir,
        font_path, offset_x, offset_y,
    )
    xs = pd.to_numeric(trial_df["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(trial_df["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    points_valid = np.isfinite(xs) & np.isfinite(ys)
    valid_x, valid_y = xs[points_valid], ys[points_valid]
    xvals = valid_x.tolist()
    yvals = valid_y.tolist()
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        xvals += [x0, x1]
        yvals += [y0, y1]
    if not xvals:
        return
    xmin = max(0, int(min(xvals) - 45))
    xmax = min(int(SCREEN_WIDTH), int(max(xvals) + 45))
    ymin = max(0, int(min(yvals) - 55))
    ymax = min(int(SCREEN_HEIGHT), int(max(yvals) + 55))
    if xmax <= xmin or ymax <= ymin:
        return
    crop = image.crop((xmin, ymin, xmax, ymax))

    fig, axes = plt.subplots(len(linkages), len(thresholds),
                             figsize=(3.45 * len(thresholds), 1.85 * len(linkages) + 0.7),
                             squeeze=False, layout="constrained")
    for row, linkage in enumerate(linkages):
        for col, threshold in enumerate(thresholds):
            ax = axes[row, col]
            labelled, summary = detect_aois_agglomerative(
                trial_df, linkage=linkage, distance_threshold_px=threshold,
                min_cluster_size=min_size,
            )
            ax.imshow(crop, extent=(xmin, xmax, ymax, ymin), origin="upper")
            if bbox is not None:
                ax.add_patch(Rectangle(
                    (bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1],
                    edgecolor="crimson", facecolor="none", linestyle="--", linewidth=0.9,
                ))
            colors = plt.get_cmap("tab20")
            for cluster_id, group in labelled.loc[labelled["AOI_ID"] >= 0].groupby("AOI_ID"):
                ax.scatter(group["FIXATION_X"], group["FIXATION_Y"],
                           s=20, color=colors(int(cluster_id) % 20), alpha=0.85,
                           edgecolors="white", linewidths=0.3)
            noise = labelled.loc[labelled["AOI_STATUS"] == "noise"]
            if len(noise):
                ax.scatter(noise["FIXATION_X"], noise["FIXATION_Y"], marker="x",
                           c="black", s=29, linewidth=1.2)
            if len(summary):
                ax.scatter(summary["AOI_CENTER_X"], summary["AOI_CENTER_Y"],
                           marker="+", c="black", s=40, linewidth=1.0)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymax, ymin)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{linkage} | {threshold:g}px\nAOIs={len(summary)}, noise={len(noise)}", fontsize=10)
    fig.suptitle(f"Participant {pid} · Trial {trial} · {stimulus}\n"
                 f"{source} · min_cluster_size={min_size}", fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Agglomerative AOI parameter sensitivity study")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--participants", nargs="+", type=int, help="Selected participants, e.g. 1 2 3")
    selection.add_argument("--all-participants", action="store_true", help="Use all saved I-DT fixation CSVs")
    parser.add_argument("--input-dir", default="output", help="Directory with XX/XX_fixations.csv")
    parser.add_argument("--trials", nargs="+", type=int, help="Restrict analysis to specified trials")
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--linkages", nargs="+", choices=LINKAGE_OPTIONS, default=list(DEFAULT_LINKAGES))
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--out-dir", default="results/parameter_grids/agglomerative")
    parser.add_argument("--plot-participant", type=int, help="Participant to plot")
    parser.add_argument("--plot-trials", nargs="+", type=int, help="Trial IDs to render for --plot-participant")
    parser.add_argument("--offset-x", type=float, default=0.0)
    parser.add_argument("--offset-y", type=float, default=0.0)
    parser.add_argument("--stimuli-dir", default="stimuli_examples")
    parser.add_argument("--font-path", default=None)
    args = parser.parse_args(argv)

    try:
        if (not args.thresholds or any(not math.isfinite(x) or x <= 0 for x in args.thresholds)
                or len(args.thresholds) != len(set(args.thresholds))):
            raise ValueError("--thresholds must contain unique finite positive values")
        if len(args.linkages) != len(set(args.linkages)):
            raise ValueError("--linkages must not contain duplicates")
        if args.min_cluster_size < 1:
            raise ValueError("--min-cluster-size must be >= 1")
        if args.plot_trials and args.plot_participant is None:
            raise ValueError("--plot-trials requires --plot-participant")
        participants = None if args.all_participants else (args.participants or [1])
        if (args.plot_participant is not None and participants is not None
                and args.plot_participant not in participants):
            raise ValueError("--plot-participant must be among --participants")
        thresholds = sorted(args.thresholds)
        files = get_fixation_files(Path(args.input_dir), participants)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        per_trial_frames = []
        plots = {}
        for participant, path in files.items():
            df = load_fixations(path, participant, args.trials)
            if df.empty:
                print(f"Participant {participant:02d}: no selected trials; skipping")
                continue
            print(f"Participant {participant:02d}: {df['TRIAL_INDEX'].nunique()} trials, "
                  f"{len(df)} fixations; {len(thresholds) * len(args.linkages)} settings", flush=True)
            for trial, trial_df in df.groupby("TRIAL_INDEX", sort=True):
                metrics, _ = trial_grid(trial_df, thresholds, args.linkages, args.min_cluster_size)
                per_trial_frames.append(metrics)
                if (participant == args.plot_participant and args.plot_trials
                        and int(trial) in args.plot_trials):
                    plots[int(trial)] = trial_df.copy()
        if not per_trial_frames:
            raise ValueError("No fixation trials matched the chosen filters")
        per_trial = pd.concat(per_trial_frames, ignore_index=True).sort_values(
            ["PARTICIPANT_ID", "TRIAL_INDEX", "LINKAGE", "DISTANCE_THRESHOLD_PX"]
        ).reset_index(drop=True)
        per_participant, overall = aggregate_metrics(per_trial)
        for name, frame in (
            ("per_trial_metrics.csv", per_trial),
            ("per_participant_metrics.csv", per_participant),
            ("overall_metrics.csv", overall),
        ):
            target = out_dir / name
            frame.to_csv(target, index=False, float_format="%.6f")
            print(f"Saved: {target}")
        overview = out_dir / "overall_comparison.png"
        plot_overview(overall, overview)
        print(f"Saved: {overview}")
        for trial, trial_df in sorted(plots.items()):
            filename = f"participant_{args.plot_participant:02d}_trial_{trial:02d}_comparison.png"
            target = out_dir / "plots" / filename
            plot_trial_comparison(trial_df, thresholds, args.linkages, args.min_cluster_size,
                                  target, args.offset_x, args.offset_y, args.stimuli_dir,
                                  args.font_path)
            print(f"Saved: {target}")
        if args.plot_trials:
            missing_plots = sorted(set(args.plot_trials) - set(plots))
            if missing_plots:
                print(f"Warning: no plotted input for trial(s) {missing_plots}")
        meta = {
            "algorithm": "agglomerative",
            "parameters": {"thresholds_px": thresholds,
                           "linkages": args.linkages,
                           "min_cluster_size": args.min_cluster_size},
            "input_files": [str(p) for p in files.values()],
            "n_participants": int(per_trial["PARTICIPANT_ID"].nunique()),
            "n_trials": int(per_trial[["PARTICIPANT_ID", "TRIAL_INDEX"]].drop_duplicates().shape[0]),
            "plot_stimulus_offset": {"x": args.offset_x, "y": args.offset_y},
            "libraries": {"scikit-learn": sklearn.__version__,
                          "pandas": pd.__version__, "numpy": np.__version__},
            "notes": [
                "AOIs are fixation clusters, not verified character-level AOIs.",
                "Noise is produced by a postprocessing min_cluster_size rule, not agglomerative itself.",
                "ARI compares the preceding threshold for the same linkage, including noise labels.",
                "A high ARI is stability, not proof of correctness; it may be trivial for one AOI.",
                "Text is approximately reconstructed for optional plots only; geometry does not influence clustering.",
                "All configurations are run independently from saved I-DT fixations. Pipeline output is not changed.",
            ],
        }
        (out_dir / "run_metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("\nOverall comparison:\n")
        cols = ["LINKAGE", "DISTANCE_THRESHOLD_PX", "N_TRIALS", "MEAN_AOIS_PER_TRIAL",
                "WEIGHTED_NOISE_PERCENT", "NO_AOI_TRIAL_PERCENT", "MEDIAN_ARI_VS_PREVIOUS_THRESHOLD"]
        print(overall[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        return per_trial, per_participant, overall
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
