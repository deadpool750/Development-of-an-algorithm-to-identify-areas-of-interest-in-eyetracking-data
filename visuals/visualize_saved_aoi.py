"""Visualize AOIs already saved by the main pipeline (no re-clustering).

Examples (run from project root):
  python -m visuals.visualize_saved_aoi --participant 1 --method agglomerative --trials 57 58 83 --offset-y 40
  python -m visuals.visualize_saved_aoi --participant 1 --method dbscan --trials 57
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from config import OUTPUT_DIR, SCREEN_HEIGHT, SCREEN_WIDTH
from visuals.visualize_aoi import (
    choose_trials,
    compute_zoom_limits,
    draw_aoi_panel,
    make_background,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot saved spatial AOIs without re-running the detector")
    parser.add_argument("--participant", type=int, required=True)
    parser.add_argument("--method", choices=("dbscan", "agglomerative", "gmm"), default="agglomerative")
    parser.add_argument("--trials", type=int, nargs="+", default=None)
    parser.add_argument("--top-n", type=int, default=6)
    parser.add_argument("--offset-x", type=float, default=0.0)
    parser.add_argument("--offset-y", type=float, default=0.0)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--stimuli-dir", default="stimuli_examples")
    parser.add_argument("--out-dir", default="aoi_visualizations")
    args = parser.parse_args()

    pid = f"{args.participant:02d}"
    root = OUTPUT_DIR / pid / "aoi"
    fix_path = root / f"{args.method}_fixations.csv"
    summary_path = root / f"{args.method}_summary.csv"
    metadata_path = root / f"{args.method}_metadata.json"
    for path in (fix_path, summary_path):
        if not path.is_file():
            parser.error(f"Missing file {path}. First run: python main.py {pid} --aoi-only --aoi-method {args.method}")

    fix = pd.read_csv(fix_path)
    summary = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    selected = choose_trials(fix, summary, args.trials, args.top_n)
    target_dir = Path(args.out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    params = metadata.get("parameters", {})
    param_text = ", ".join(f"{k}={v}" for k, v in params.items())

    for trial in selected:
        trial_fix = fix.loc[fix["TRIAL_INDEX"].eq(trial)].copy()
        trial_summary = summary.loc[summary["TRIAL_INDEX"].eq(trial)].copy()
        if trial_fix.empty:
            print(f"Skip trial {trial}: no saved fixations")
            continue
        non_missing = trial_fix["TrialTextShown"].dropna() if "TrialTextShown" in trial_fix else pd.Series(dtype=object)
        stimulus = str(non_missing.iloc[0]) if len(non_missing) else f"Trial {trial}"
        image, bbox, source = make_background(
            stimulus, SCREEN_WIDTH, SCREEN_HEIGHT, args.stimuli_dir,
            args.font_path, args.offset_x, args.offset_y,
        )
        ids = sorted(trial_summary["AOI_ID"].astype(int).unique().tolist()) if len(trial_summary) else []
        cmap = plt.get_cmap("tab20")
        colors = {i: cmap(j % 20) for j, i in enumerate(ids)}

        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
        draw_aoi_panel(
            axes[0], image, SCREEN_WIDTH, SCREEN_HEIGHT, trial_fix, trial_summary,
            bbox, colors, "Full screen view",
        )
        axes[0].set_ylabel("Y [px]")
        xlim, ylim = compute_zoom_limits(
            SCREEN_WIDTH, SCREEN_HEIGHT, bbox, trial_fix, trial_summary,
            180, 120,
        )
        draw_aoi_panel(
            axes[1], image, SCREEN_WIDTH, SCREEN_HEIGHT, trial_fix, trial_summary,
            bbox, colors, "Zoomed AOI view", xlim=xlim, ylim=ylim,
        )
        handles = [
            Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="none",
                   markeredgecolor="crimson", label="Stimulus bounding box"),
            Line2D([0], [0], marker="P", linestyle="None", color="black",
                   label="AOI centroid"),
        ]
        for i in ids:
            handles.append(Line2D([0], [0], marker="o", linestyle="None",
                                  color=colors[i], label=f"AOI {i}"))
        if trial_fix["AOI_STATUS"].eq("noise").any():
            handles.append(Line2D([0], [0], marker="x", linestyle="None",
                                  color="dimgray", label="Noise"))
        axes[1].legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.92)
        n_noise = int(trial_fix["AOI_STATUS"].eq("noise").sum())
        fig.suptitle(
            f"Participant {pid} | Trial {trial} | {stimulus} | {args.method}\n"
            f"{source} | {param_text} | AOIs={len(ids)}, "
            f"fixations={len(trial_fix)}, noise={n_noise}",
            fontsize=10,
        )
        output = target_dir / f"participant_{pid}_trial_{trial:02d}_aoi_{args.method}.png"
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
