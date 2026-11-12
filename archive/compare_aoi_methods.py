"""Compare DBSCAN and three Agglomerative configurations on identical I-DT fixations.

Examples (run from repository root):
    python -m visuals.compare_aoi_methods --participant 1 --trials 57 58 83 --offset-y 40
    python -m visuals.compare_aoi_methods --participant 1 --trials 1 3 10 57 58 83 --offset-y 40

Outputs go to aoi_method_comparison/ and NEVER overwrite the AOI pipeline's
saved results. Each panel re-runs the existing detector on the SAME fixation rows.
AOIs represent spatial fixation clusters, not validated character AOIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Supports both `python -m visuals.compare_aoi_methods` and direct PyCharm launch.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import sklearn

from config import OUTPUT_DIR, SCREEN_HEIGHT, SCREEN_WIDTH
from src.aoi.agglomerative import detect_aois_agglomerative
from src.aoi.dbscan import detect_aois_dbscan
from visuals.visualize_aoi import make_background

# Deliberately fixed comparison settings, independent from current config.py
# defaults. Change here ONLY if a different controlled experiment is desired.
SETTINGS = (
    {"method": "dbscan", "label": "DBSCAN | eps=20 px, min_samples=2",
     "parameters": {"eps_px": 20.0, "min_samples": 2}},
    {"method": "agglomerative", "label": "Agglomerative | complete, 50 px",
     "parameters": {"distance_threshold_px": 50.0, "linkage": "complete", "min_cluster_size": 2}},
    {"method": "agglomerative", "label": "Agglomerative | complete, 60 px",
     "parameters": {"distance_threshold_px": 60.0, "linkage": "complete", "min_cluster_size": 2}},
    {"method": "agglomerative", "label": "Agglomerative | average, 40 px",
     "parameters": {"distance_threshold_px": 40.0, "linkage": "average", "min_cluster_size": 2}},
)


def stimulus_for_trial(trial_df: pd.DataFrame, trial: int) -> str:
    if "TrialTextShown" in trial_df.columns:
        text = trial_df["TrialTextShown"].dropna().astype(str).str.strip()
        text = text[text.ne("")]
        if not text.empty:
            return text.iloc[0]
    return f"Trial {trial}"


def _zoom_limits(trial_df, text_bbox, pad_x: float, pad_y: float):
    """Common limits for all four panels, based only on input data/stimulus."""
    xs = pd.to_numeric(trial_df["FIXATION_X"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(trial_df["FIXATION_Y"], errors="coerce").to_numpy(dtype=float)
    good = np.isfinite(xs) & np.isfinite(ys)
    xvals = xs[good].tolist()
    yvals = ys[good].tolist()
    if text_bbox is not None:
        x0, y0, x1, y1 = text_bbox
        xvals.extend([x0, x1]); yvals.extend([y0, y1])
    if not xvals:
        return (0.0, float(SCREEN_WIDTH)), (float(SCREEN_HEIGHT), 0.0)
    xmin = float(min(xvals) - pad_x)
    xmax = float(max(xvals) + pad_x)
    ymin = float(min(yvals) - pad_y)
    ymax = float(max(yvals) + pad_y)
    # Keep narrow trials readable but do not force a crop of long stimuli.
    if xmax - xmin < 280:
        center = (xmin + xmax) / 2
        xmin, xmax = center - 140, center + 140
    if ymax - ymin < 145:
        center = (ymin + ymax) / 2
        ymin, ymax = center - 72.5, center + 72.5
    xmin, xmax = max(0, xmin), min(SCREEN_WIDTH, xmax)
    ymin, ymax = max(0, ymin), min(SCREEN_HEIGHT, ymax)
    return (xmin, xmax), (ymax, ymin)  # Screen Y increases downwards.


def _draw_panel(ax, image, bbox, labelled, summary, title, metrics, xlim, ylim):
    ax.imshow(image, extent=(0, SCREEN_WIDTH, SCREEN_HEIGHT, 0), origin="upper", zorder=0)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                               edgecolor="crimson", facecolor="none", ls="--",
                               lw=1.2, alpha=0.8, zorder=1))
    cmap = plt.get_cmap("tab20")
    clusters = labelled.loc[labelled["AOI_STATUS"].eq("cluster")]
    for aoi_id, points in clusters.groupby("AOI_ID", sort=True):
        color = cmap(int(aoi_id) % 20)
        ax.scatter(points["FIXATION_X"], points["FIXATION_Y"],
                   s=27, facecolors=[color], edgecolors="white",
                   linewidths=0.4, alpha=0.86, zorder=3)

    for _, row in summary.iterrows():
        aoi_id = int(row["AOI_ID"])
        color = cmap(aoi_id % 20)
        x0, x1 = float(row["FIXATION_X_MIN"]), float(row["FIXATION_X_MAX"])
        y0, y1 = float(row["FIXATION_Y_MIN"]), float(row["FIXATION_Y_MAX"])
        # These rectangles surround fixation centres, NOT visual stimulus AOIs.
        if x1 - x0 > 0.5 or y1 - y0 > 0.5:
            ax.add_patch(Rectangle((x0, y0), max(1.0, x1-x0), max(1.0, y1-y0),
                                   fill=False, edgecolor=color, lw=1.0,
                                   alpha=0.7, zorder=2))
        ax.scatter([row["AOI_CENTER_X"]], [row["AOI_CENTER_Y"]],
                   s=85, marker="P", c=[color], edgecolors="black",
                   linewidths=0.7, zorder=4)

    noise = labelled.loc[labelled["AOI_STATUS"].eq("noise")]
    if not noise.empty:
        ax.scatter(noise["FIXATION_X"], noise["FIXATION_Y"],
                   s=50, marker="x", color="#454545", linewidths=1.1, zorder=5)
    invalid = labelled.loc[labelled["AOI_STATUS"].eq("invalid")]
    if not invalid.empty:
        # Invalid/unlocatable points have no meaningful screen location.
        ax.text(0.98, 0.03, f"Invalid: {len(invalid)}", ha="right", va="bottom",
                transform=ax.transAxes, fontsize=8,
                bbox={"facecolor":"white", "alpha":0.85, "edgecolor":"none"})
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)
    ax.set_xlabel("X [px]", fontsize=9)
    ax.set_ylabel("Y [px]", fontsize=9)
    ari = metrics["ARI_VS_DBSCAN"]
    ari_txt = "reference" if pd.isna(ari) else f"ARI vs DBSCAN: {ari:.3f}"
    ax.set_title(f"{title}\nAOIs: {metrics['N_AOIS']}  |  Noise: {metrics['N_NOISE']} "
                 f"({metrics['NOISE_PERCENT_VALID']:.1f}%)  |  {ari_txt}",
                 fontsize=10, pad=8)


def calculate_one(trial_df: pd.DataFrame, settings: dict):
    if settings["method"] == "dbscan":
        return detect_aois_dbscan(trial_df, **settings["parameters"])
    return detect_aois_agglomerative(trial_df, **settings["parameters"])


def generate_comparison(trial_df: pd.DataFrame, participant: str, trial: int,
                        output_dir: Path, *, offset_x: float, offset_y: float,
                        stimuli_dir: str, font_path: str | None,
                        zoom_pad_x: float, zoom_pad_y: float) -> list[dict]:
    stimulus = stimulus_for_trial(trial_df, trial)
    bg_image, bbox, source = make_background(
        stimulus, SCREEN_WIDTH, SCREEN_HEIGHT,
        stimuli_dir, font_path, offset_x, offset_y,
    )
    xlim, ylim = _zoom_limits(trial_df, bbox, zoom_pad_x, zoom_pad_y)
    results = [calculate_one(trial_df, setting) for setting in SETTINGS]
    ref_labels = results[0][0]["AOI_ID"].to_numpy(dtype=int)
    ref_valid = results[0][0]["AOI_STATUS"].ne("invalid").to_numpy(dtype=bool)

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5), layout="constrained")
    metric_rows = []
    for setting, (labelled, summary), ax in zip(SETTINGS, results, axes.flat):
        status = labelled["AOI_STATUS"]
        n_valid = int(status.ne("invalid").sum())
        n_noise = int(status.eq("noise").sum())
        n_clustered = int(status.eq("cluster").sum())
        if setting is SETTINGS[0]:
            ari = float("nan")
        else:
            valid_both = ref_valid & status.ne("invalid").to_numpy(dtype=bool)
            ari = (float(adjusted_rand_score(
                ref_labels[valid_both], labelled.loc[valid_both, "AOI_ID"].to_numpy(dtype=int)
            )) if valid_both.sum() >= 2 else float("nan"))
        record = {
            "PARTICIPANT_ID": participant,
            "TRIAL_INDEX": int(trial),
            "STIMULUS": stimulus,
            "METHOD": setting["method"],
            "CONFIGURATION": setting["label"],
            "PARAMETERS": json.dumps(setting["parameters"], sort_keys=True),
            "N_FIXATIONS": int(len(labelled)),
            "N_VALID_FIXATIONS": n_valid,
            "N_AOIS": int(len(summary)),
            "N_CLUSTERED": n_clustered,
            "N_NOISE": n_noise,
            "NOISE_PERCENT_VALID": 100 * n_noise / n_valid if n_valid else float("nan"),
            "ARI_VS_DBSCAN": ari,
        }
        metric_rows.append(record)
        _draw_panel(ax, bg_image, bbox, labelled, summary, setting["label"], record,
                    xlim, ylim)

    fig.suptitle(f"Participant {participant} | Trial {int(trial)} | {stimulus} "
                 f"({len(trial_df)} I-DT fixations)", fontsize=14)
    source_note = ("original stimulus image" if source.startswith("original")
                   else "approximate reconstructed stimulus")
    fig.text(0.5, 0.007,
             "Identical input fixations and axes. Colors/IDs are local to each method. "
             "+ = AOI centre; x = noise.\n"
             "Rectangles show fixation-centre spread, not character boundaries. "
             f"ARI includes noise. Background: {source_note}.",
             ha="center", va="bottom", fontsize=8)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"participant_{participant}_trial_{int(trial):02d}_comparison.png"
    fig.savefig(out_path, dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")
    return metric_rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Side-by-side DBSCAN vs three Agglomerative settings on identical I-DT fixations."
    )
    parser.add_argument("--participant", required=True, type=int,
                        help="Participant number, e.g. 1 for 01")
    parser.add_argument("--trials", nargs="+", type=int, default=[57, 58, 83],
                        help="Trial numbers, e.g. --trials 1 3 10 57 58 83")
    parser.add_argument("--fixations-csv", default=None,
                        help="Optional explicit path to saved one-row-per-fixation CSV")
    parser.add_argument("--offset-x", type=float, default=0.0,
                        help="Horizontal offset for reconstructed stimulus ONLY")
    parser.add_argument("--offset-y", type=float, default=40.0,
                        help="Vertical offset for reconstructed stimulus ONLY")
    parser.add_argument("--stimuli-dir", default="stimuli_examples",
                        help="Optional folder with original stimulus images")
    parser.add_argument("--font-path", default=None,
                        help="Optional path to Verdana or other stimulus font")
    parser.add_argument("--zoom-pad-x", type=float, default=70.0)
    parser.add_argument("--zoom-pad-y", type=float, default=60.0)
    parser.add_argument("--out-dir", default="aoi_method_comparison")
    args = parser.parse_args(argv)

    if args.participant < 0:
        parser.error("--participant must be a nonnegative integer")
    if not args.trials or any(trial < 0 for trial in args.trials):
        parser.error("--trials must contain nonnegative trial numbers")
    pid = f"{args.participant:02d}"
    input_path = (Path(args.fixations_csv) if args.fixations_csv else
                  OUTPUT_DIR / pid / f"{pid}_fixations.csv")
    if not input_path.is_file():
        parser.error(f"Missing I-DT fixation CSV: {input_path}. "
                     "First run: python main.py " + pid)
    try:
        trial_data = pd.read_csv(input_path, dtype={"TrialTextShown": "string"})
        required = {"TRIAL_INDEX", "FIXATION_X", "FIXATION_Y"}
        if missing := (required - set(trial_data.columns)):
            parser.error(f"Missing columns in {input_path}: {sorted(missing)}")
        trial_data["TRIAL_INDEX"] = pd.to_numeric(trial_data["TRIAL_INDEX"], errors="coerce")
        if "PARTICIPANT_ID" in trial_data.columns:
            participant_values = trial_data["PARTICIPANT_ID"].dropna().astype(str)
            participant_values = participant_values.str.strip().str.replace(r"^0+(?=\d)", "", regex=True)
            if not participant_values.empty and not participant_values.eq(str(args.participant)).all():
                parser.error(f"Input contains participants other than {pid}")
        trial_data["PARTICIPANT_ID"] = pid
        output = Path(args.out_dir)
        rows = []
        for trial in dict.fromkeys(args.trials):  # ordered, unique
            selection = trial_data.loc[trial_data["TRIAL_INDEX"].eq(trial)].copy()
            if selection.empty:
                print(f"Warning: participant {pid}, trial {trial} not found; skipping.")
                continue
            rows.extend(generate_comparison(
                selection, pid, trial, output,
                offset_x=args.offset_x, offset_y=args.offset_y,
                stimuli_dir=args.stimuli_dir, font_path=args.font_path,
                zoom_pad_x=args.zoom_pad_x, zoom_pad_y=args.zoom_pad_y,
            ))
        if not rows:
            parser.error("No requested trials have fixation data")
        metrics_path = output / f"participant_{pid}_comparison_metrics.csv"
        pd.DataFrame(rows).to_csv(metrics_path, index=False, float_format="%.5f")
        metadata = {
            "participant_id": pid,
            "input_csv": str(input_path),
            "trials_processed": sorted(set(int(r["TRIAL_INDEX"]) for r in rows)),
            "settings": list(SETTINGS),
            "scikit_learn_version": sklearn.__version__,
            "stimulus_offset_px": {"x": args.offset_x, "y": args.offset_y},
            "notes": "No pipeline output is changed; ARI includes noise labels. "
                     "Colored cluster IDs are per-method, not matching anatomical/stimulus AOIs. "
                     "Default stimulus is reconstructed (approximate), unless original image found."
        }
        metadata_path = output / f"participant_{pid}_comparison_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved metrics: {metrics_path}")
        print(f"Saved metadata: {metadata_path}")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
