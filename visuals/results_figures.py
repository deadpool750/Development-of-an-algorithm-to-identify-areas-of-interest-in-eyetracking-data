"""Generate separate Results figures from saved experiment tables."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METHODS = ["DBSCAN", "Agglomerative", "GMM"]
COLORS = {
    "DBSCAN": "#0072B2",
    "Agglomerative": "#D55E00",
    "GMM": "#009E73",
}


def read_csv(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"Empty input table: {path}")
    return df


def latest_completed_gmm():
    root = ROOT / "results" / "parameter_grids" / "gmm"
    candidates = []
    for folder in sorted(root.glob("run_*")):
        metadata = folder / "metadata.json"
        metrics = folder / "overall_metrics.csv"
        if metadata.is_file() and metrics.is_file():
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if info.get("completed") is True:
                candidates.append(folder)

    if not candidates:
        raise FileNotFoundError(
            "No completed GMM run found. "
            "Use --gmm-dir to specify its run_... folder."
        )
    return candidates[-1]


def new_plot(figsize=(7.2, 4.5)):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, output, name):
    for extension in ("pdf", "png"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}.pdf + .png")


def load_eyelink(folder):
    if folder is None:
        candidates = []
        for candidate in sorted((ROOT/'results'/'eyelink_comparison').glob('run_*')):
            metadata = candidate/'metadata.json'
            if metadata.is_file() and (candidate/'paired_trials.csv').is_file():
                if json.loads(metadata.read_text(encoding='utf-8')).get('completed') is True:
                    candidates.append(candidate)
        if not candidates:
            raise FileNotFoundError('No completed EyeLink run. Use --eyelink-dir or --skip-eyelink.')
        folder = candidates[-1]
    metadata_path = folder/'metadata.json'
    if not metadata_path.is_file():
        raise FileNotFoundError(f'Missing EyeLink provenance: {metadata_path}')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('completed') is not True or metadata.get('threshold_ms') != 100:
        raise ValueError('EyeLink figures require a completed comparison with a 100 ms reference threshold.')
    print(f'EyeLink input: {folder}')
    columns = ['PARTICIPANT_ID', 'TRIAL_INDEX', 'N_IDT', 'N_EYELINK_ALL', 'N_EYELINK_FILTERED',
               'MEDIAN_DURATION_IDT_MS', 'MEDIAN_DURATION_EYELINK_ALL_MS',
               'MEDIAN_DURATION_EYELINK_FILTERED_MS']
    df = read_csv(folder/'paired_trials.csv', columns)
    if df.duplicated(['PARTICIPANT_ID', 'TRIAL_INDEX']).any():
        raise ValueError('Duplicate EyeLink participant/trial pairs.')
    if 'STATUS' in df and not df.STATUS.eq('included').all():
        raise ValueError('EyeLink table contains excluded trials.')
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors='raise')
        values = df[col].to_numpy(float)
        allow_missing = col == 'MEDIAN_DURATION_EYELINK_FILTERED_MS'
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(f'Invalid values in {col}.')
    for col in ['PARTICIPANT_ID', 'TRIAL_INDEX', 'N_IDT', 'N_EYELINK_ALL', 'N_EYELINK_FILTERED']:
        if (df[col] < 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f'Invalid integer values in {col}.')
    if (df[['PARTICIPANT_ID', 'TRIAL_INDEX', 'N_IDT', 'N_EYELINK_ALL']] <= 0).any().any():
        raise ValueError('Paired trials must have positive identifiers and observed events.')
    if (df.N_EYELINK_FILTERED > df.N_EYELINK_ALL).any():
        raise ValueError('Filtered reference count exceeds full count.')
    for variant in ['ALL', 'FILTERED']:
        durations = df['MEDIAN_DURATION_EYELINK_'+variant+'_MS']
        present = df['N_EYELINK_'+variant] > 0
        if durations[present].isna().any() or (durations[present] <= 0).any():
            raise ValueError('Observed reference events require positive median duration.')
        if durations[~present].notna().any():
            raise ValueError('Empty reference groups must have missing duration summaries.')
    if (df.MEDIAN_DURATION_IDT_MS <= 0).any():
        raise ValueError('I-DT durations must be positive.')
    return df


def plot_eyelink(df, output):
    # Each point represents one participant, not one independent trial.
    counts = df.groupby('PARTICIPANT_ID')[['N_IDT', 'N_EYELINK_ALL', 'N_EYELINK_FILTERED']].sum()
    x = np.arange(len(counts))
    fig, ax = new_plot((10, 4.8))
    for column, label, color in [('N_IDT', 'I-DT', '#0072B2'),
                                 ('N_EYELINK_ALL', 'EyeLink: all', '#D55E00'),
                                 ('N_EYELINK_FILTERED', 'EyeLink: at least 100 ms', '#009E73')]:
        ax.plot(x, counts[column], marker='o', ms=4, lw=1, label=label, color=color)
    ax.set_xticks(x, [f'{int(pid):02d}' for pid in counts.index], fontsize=8)
    ax.set_xlabel('Participant')
    ax.set_ylabel('Fixations in paired trials')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    save(fig, output, 'results_eyelink_fixation_counts')

    fig, ax = new_plot((10, 4.8))
    for variant, label, color in [('ALL', 'EyeLink: all', '#D55E00'),
                                 ('FILTERED', 'EyeLink: at least 100 ms', '#009E73')]:
        differences = df.MEDIAN_DURATION_IDT_MS - df['MEDIAN_DURATION_EYELINK_'+variant+'_MS']
        values = differences.groupby(df.PARTICIPANT_ID).median().reindex(counts.index)
        ax.plot(x, values, marker='o', ms=4, lw=1, label=label, color=color)
    ax.axhline(0, color='black', lw=1, ls='--')
    ax.set_xticks(x, [f'{int(pid):02d}' for pid in counts.index], fontsize=8)
    ax.set_xlabel('Participant')
    ax.set_ylabel('Median paired difference in trial-median duration [ms]')
    ax.legend(frameon=False)
    save(fig, output, 'results_eyelink_duration_differences')


def main():
    parser = argparse.ArgumentParser(
        description="Generate separate thesis Results figures from saved CSVs."
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "figures" / "results"
    )
    parser.add_argument(
        "--fixation-summary", type=Path,
        default=ROOT / "output" / "all_participants_fixation_summary.csv"
    )
    parser.add_argument(
        "--dbscan-dir", type=Path,
        default=ROOT / "results" / "parameter_grids" / "dbscan"
    )
    parser.add_argument(
        "--agglomerative-dir", type=Path,
        default=ROOT / "results" / "parameter_grids" / "agglomerative"
    )
    parser.add_argument(
        "--comparison-dir", type=Path,
        default=ROOT / "results" / "comparison"
    )
    parser.add_argument(
        "--geometry-dir", type=Path,
        default=ROOT / "results" / "geometry"
    )
    parser.add_argument(
        "--gmm-dir", type=Path,
        help="Completed GMM run_... folder; latest completed run by default."
    )
    parser.add_argument('--eyelink-dir', type=Path, help='Completed EyeLink comparison run containing paired_trials.csv.')
    parser.add_argument('--skip-eyelink', action='store_true', help='Generate only the original eleven AOI figures.')
    args = parser.parse_args()
    if args.skip_eyelink and args.eyelink_dir:
        parser.error('--skip-eyelink cannot be combined with --eyelink-dir.')
    eye = None if args.skip_eyelink else load_eyelink(args.eyelink_dir)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    gmm_dir = args.gmm_dir or latest_completed_gmm()
    print(f"GMM input: {gmm_dir}")

    # Read all inputs before producing figures.
    fix = read_csv(
        args.fixation_summary,
        ["PARTICIPANT_ID", "N_FIXATIONS"],
    )
    db = read_csv(
        args.dbscan_dir / "overall_parameter_metrics.csv",
        ["EPS_PX", "MIN_SAMPLES", "WEIGHTED_NOISE_PERCENT"],
    )
    ag = read_csv(
        args.agglomerative_dir / "overall_metrics.csv",
        ["LINKAGE", "DISTANCE_THRESHOLD_PX", "MEAN_AOIS_PER_TRIAL"],
    )
    gm = read_csv(
        gmm_dir / "overall_metrics.csv",
        ["configuration", "mean_ari_vs_baseline", "single_aoi_percent"],
    )
    participants = read_csv(
        args.comparison_dir / "per_participant_comparison.csv",
        ["PARTICIPANT_ID", "METHOD", "WEIGHTED_COVERAGE_PERCENT"],
    )
    geometry = read_csv(
        args.geometry_dir / "summary_by_tolerance.csv",
        ["GROUP_SIZE", "TOLERANCE_Y_PX", "METHOD",
         "GEOMETRY_COVERAGE_PCT", "MEAN_PARTICIPANT_ARI"],
    )
    stability = read_csv(
        args.comparison_dir / "stability_summary.csv",
        ["METHOD", "MEAN_STABILITY_ARI", "MEDIAN_STABILITY_ARI"],
    )

    if gm["configuration"].duplicated().any():
        raise ValueError("Duplicate GMM configuration rows.")
    gm = gm.set_index("configuration")

    required_configs = [
        "baseline", "structure_diag_4", "structure_diag_8",
        "structure_diag_10", "structure_full_4", "structure_full_6",
        "structure_full_8", "structure_full_10",
        "reg_covar_0.01", "reg_covar_0.1", "reg_covar_10.0",
    ]
    missing = set(required_configs) - set(gm.index)
    if missing:
        raise ValueError(f"GMM table lacks configurations: {sorted(missing)}")

    if participants.duplicated(["PARTICIPANT_ID", "METHOD"]).any():
        raise ValueError("Duplicate participant/method rows.")

    wide = participants.pivot(
        index="PARTICIPANT_ID",
        columns="METHOD",
        values="WEIGHTED_COVERAGE_PERCENT",
    )
    if not set(METHODS).issubset(wide.columns):
        raise ValueError("Participant comparison lacks one of the methods.")
    if wide[METHODS].isna().any().any():
        raise ValueError("Participant comparison has missing method results.")

    if stability["METHOD"].duplicated().any():
        raise ValueError("Duplicate stability method rows.")
    stability = stability.set_index("METHOD").loc[METHODS]

    for group_size in (1, 2, 3):
        for method in METHODS:
            rows = geometry[
                (geometry["GROUP_SIZE"] == group_size)
                & (geometry["METHOD"] == method)
            ]
            if rows.empty or rows["TOLERANCE_Y_PX"].duplicated().any():
                raise ValueError(
                    f"Missing or duplicate geometry rows: {group_size}, {method}"
                )

    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Fixation counts by participant.
    fix = fix.sort_values("PARTICIPANT_ID")
    fig, ax = new_plot((9.0, 4.5))
    x = np.arange(len(fix))
    ax.bar(x, fix["N_FIXATIONS"], color="#0072B2", width=0.8)
    ax.set_xticks(
        x, [f"{int(pid):02d}" for pid in fix["PARTICIPANT_ID"]],
        fontsize=8,
    )
    ax.set_xlabel("Participant")
    ax.set_ylabel("Number of I-DT fixations")
    ax.set_ylim(bottom=0)
    save(fig, args.output, "results_fixation_counts")

    # 2. DBSCAN parameter sensitivity.
    fig, ax = new_plot()
    for minimum, rows in db.groupby("MIN_SAMPLES"):
        rows = rows.sort_values("EPS_PX")
        ax.plot(
            rows["EPS_PX"], rows["WEIGHTED_NOISE_PERCENT"],
            marker="o", label=f"Minimum neighbours: {int(minimum)}",
        )
    ax.set_xlabel("Neighbourhood radius [px]")
    ax.set_ylabel("Unassigned fixations [%]")
    ax.set_xticks(sorted(db["EPS_PX"].unique()))
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    save(fig, args.output, "results_dbscan_parameter_coverage")

    # 3. Agglomerative parameter sensitivity.
    fig, ax = new_plot()
    for linkage, rows in ag.groupby("LINKAGE"):
        rows = rows.sort_values("DISTANCE_THRESHOLD_PX")
        ax.plot(
            rows["DISTANCE_THRESHOLD_PX"],
            rows["MEAN_AOIS_PER_TRIAL"],
            marker="o", label=str(linkage).capitalize(),
        )
    ax.set_xlabel("Distance threshold [px]")
    ax.set_ylabel("Mean retained AOIs per trial")
    ax.set_xticks(sorted(ag["DISTANCE_THRESHOLD_PX"].unique()))
    ax.set_ylim(bottom=0)
    ax.legend(title="Linkage", frameon=False)
    save(fig, args.output, "results_agglomerative_aoi_count")

    # 4. GMM covariance structure and component limit.
    fig, ax = new_plot()
    limits = [4, 6, 8, 10]
    for covariance, color in [("diag", "#0072B2"), ("full", "#D55E00")]:
        names = [
            "baseline" if covariance == "diag" and k == 6
            else f"structure_{covariance}_{k}"
            for k in limits
        ]
        ax.plot(
            limits, gm.loc[names, "mean_ari_vs_baseline"].to_numpy(),
            marker="o", color=color,
            label="Diagonal covariance" if covariance == "diag"
            else "Full covariance",
        )
    ax.set_xlabel("Maximum number of components")
    ax.set_ylabel("Mean ARI relative to baseline")
    ax.set_xticks(limits)
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False)
    save(fig, args.output, "results_gmm_structure_agreement")

    # 5. GMM regularisation.
    fig, ax = new_plot()
    values = [0.01, 0.1, 1.0, 10.0]
    names = [
        "reg_covar_0.01", "reg_covar_0.1",
        "baseline", "reg_covar_10.0",
    ]
    ax.plot(
        values, gm.loc[names, "single_aoi_percent"].to_numpy(),
        marker="o", color="#009E73",
    )
    ax.set_xscale("log")
    ax.set_xticks(values, ["0.01", "0.1", "1", "10"])
    ax.set_xlabel("Covariance regularisation")
    ax.set_ylabel("Trials with one retained AOI [%]")
    ax.set_ylim(0, 100)
    save(fig, args.output, "results_gmm_regularisation")

    # 6. Participant-level assignment coverage.
    fig, ax = new_plot()
    arrays = [wide[method].to_numpy() for method in METHODS]
    boxes = ax.boxplot(
        arrays, positions=[1, 2, 3], widths=0.45,
        patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    rng = np.random.default_rng(42)
    for i, (method, values) in enumerate(zip(METHODS, arrays), start=1):
        boxes["boxes"][i - 1].set_facecolor(COLORS[method])
        boxes["boxes"][i - 1].set_alpha(0.22)
        ax.scatter(
            i + rng.uniform(-0.12, 0.12, len(values)), values,
            s=22, color=COLORS[method], alpha=0.8, zorder=3,
        )
    ax.set_xticks([1, 2, 3], METHODS)
    ax.set_ylabel("Assigned fixations per participant [%]")
    ax.set_ylim(0, 103)
    save(fig, args.output, "results_assignment_by_participant")

    # 7. Geometric coverage; identical reference across methods.
    coverage = geometry[
        (geometry["GROUP_SIZE"] == 1)
        & (geometry["METHOD"] == "DBSCAN")
    ].sort_values("TOLERANCE_Y_PX")

    fig, ax = new_plot()
    ax.plot(
        coverage["TOLERANCE_Y_PX"], coverage["GEOMETRY_COVERAGE_PCT"],
        marker="o", color="#0072B2",
    )
    ax.set_xlabel("Vertical margin per side [px]")
    ax.set_ylabel("Fixations inside geometric reference [%]")
    ax.set_xticks(coverage["TOLERANCE_Y_PX"])
    ax.set_ylim(0, 100)
    save(fig, args.output, "results_geometry_coverage")

    # 8–10. Separate ARI figure for each character-group size.
    for group_size in (1, 2, 3):
        fig, ax = new_plot()
        for method in METHODS:
            rows = geometry[
                (geometry["GROUP_SIZE"] == group_size)
                & (geometry["METHOD"] == method)
            ].sort_values("TOLERANCE_Y_PX")
            ax.plot(
                rows["TOLERANCE_Y_PX"], rows["MEAN_PARTICIPANT_ARI"],
                marker="o", color=COLORS[method], label=method,
            )
        ax.set_xlabel("Vertical margin per side [px]")
        ax.set_ylabel("Participant-macro ARI")
        ax.set_xticks(sorted(geometry["TOLERANCE_Y_PX"].unique()))
        # Shared limits allow direct comparison between the three figures.
        all_ari = geometry["MEAN_PARTICIPANT_ARI"]
        ax.set_ylim(min(0, float(all_ari.min()) - 0.03), 1)
        ax.legend(frameon=False)
        save(fig, args.output, f"results_geometry_ari_group_{group_size}")

    # 11. Stability summaries, without invented uncertainty intervals.
    fig, ax = new_plot()
    x = np.arange(len(METHODS))
    width = 0.34
    ax.bar(
        x - width / 2, stability["MEAN_STABILITY_ARI"],
        width, label="Mean", color="#0072B2",
    )
    ax.bar(
        x + width / 2, stability["MEDIAN_STABILITY_ARI"],
        width, label="Median", color="#E69F00",
    )
    ax.set_xticks(x, METHODS)
    ax.set_ylabel("ARI between original and perturbed partitions")
    ax.set_ylim(0, 1.06)
    ax.legend(frameon=False)
    save(fig, args.output, "results_stability_ari")

    if eye is not None:
        plot_eyelink(eye, args.output)

    print(f"\nFinished. Upload the PDFs from:\n{args.output}")


if __name__ == "__main__":
    main()