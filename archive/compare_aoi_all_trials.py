
"""Compare DBSCAN and Agglomerative Clustering across all saved trials."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import adjusted_rand_score
from src.aoi.dbscan import detect_aois_dbscan
from src.aoi.agglomerative import detect_aois_agglomerative
from src.categories import categorize_stimulus


# Configurations selected for comparison
SETTINGS = [
    (
        "DBSCAN_20_2",
        "dbscan",
        {"eps_px": 20.0, "min_samples": 2},
    ),
    (
        "AGG_complete_50",
        "agglomerative",
        {
            "distance_threshold_px": 50.0,
            "linkage": "complete",
            "min_cluster_size": 2,
        },
    ),
    (
        "AGG_complete_60",
        "agglomerative",
        {
            "distance_threshold_px": 60.0,
            "linkage": "complete",
            "min_cluster_size": 2,
        },
    ),
    (
        "AGG_average_40",
        "agglomerative",
        {
            "distance_threshold_px": 40.0,
            "linkage": "average",
            "min_cluster_size": 2,
        },
    ),
]

METHOD_ORDER = [setting[0] for setting in SETTINGS]


def fixation_bin(n: int) -> str:
    if n <= 5:
        return "01-05"
    if n <= 15:
        return "06-15"
    if n <= 30:
        return "16-30"
    return "31+"


def measure_result(
    labelled: pd.DataFrame,
    summary: pd.DataFrame,
) -> dict:

    status = labelled["AOI_STATUS"]
    valid = status.ne("invalid")

    n_valid = int(valid.sum())
    n_noise = int(status.eq("noise").sum())
    n_clustered = int(status.eq("cluster").sum())

    cluster_sizes = (
        labelled.loc[status.eq("cluster")]
        .groupby("AOI_ID")
        .size()
    )

    largest = (
        int(cluster_sizes.max())
        if len(cluster_sizes)
        else 0
    )

    return {
        "N_FIXATIONS": int(len(labelled)),
        "N_VALID": n_valid,
        "N_INVALID": int(len(labelled) - n_valid),
        "N_AOIS": int(len(summary)),
        "N_CLUSTERED": n_clustered,
        "N_NOISE": n_noise,
        "NOISE_PERCENT": (
            100 * n_noise / n_valid if n_valid else np.nan
        ),
        "LARGEST_CLUSTER_N": largest,
        "LARGEST_CLUSTER_PERCENT": (
            100 * largest / n_valid if n_valid else np.nan
        ),
    }


def summarize(group: pd.DataFrame) -> dict:

    valid = int(group["N_VALID"].sum())
    noise = int(group["N_NOISE"].sum())
    valid_ari = group["ARI_VS_DBSCAN"].dropna()

    return {
        "N_TRIALS": int(len(group)),
        "N_FIXATIONS": int(group["N_FIXATIONS"].sum()),
        "MEAN_AOIS": float(group["N_AOIS"].mean()),
        "MEDIAN_AOIS": float(group["N_AOIS"].median()),
        "MEAN_AOI_DELTA_VS_DBSCAN": float(
            group["AOI_DELTA_VS_DBSCAN"].mean()
        ),
        "WEIGHTED_NOISE_PERCENT": (
            100 * noise / valid if valid else np.nan
        ),
        "PERCENT_ZERO_AOI": (
            100 * float(group["N_AOIS"].eq(0).mean())
        ),
        "PERCENT_ONE_AOI": (
            100 * float(group["N_AOIS"].eq(1).mean())
        ),
        "PERCENT_LARGEST_GE_80": (
            100 * float(
                group["LARGEST_CLUSTER_PERCENT"].ge(80).mean()
            )
        ),
        "MEAN_ARI_VS_DBSCAN": (
            float(valid_ari.mean()) if len(valid_ari) else np.nan
        ),
        "MEDIAN_ARI_VS_DBSCAN": (
            float(valid_ari.median()) if len(valid_ari) else np.nan
        ),
    }


def aggregate(
    table: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    rows = []

    for keys, group in table.groupby(columns, sort=False):

        if not isinstance(keys, tuple):
            keys = (keys,)

        rows.append({
            **dict(zip(columns, keys)),
            **summarize(group),
        })

    return pd.DataFrame(rows)


def plot_overall(
    overall: pd.DataFrame,
    path: Path,
) -> None:

    d = overall.set_index("METHOD").reindex(METHOD_ORDER)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9),
        layout="constrained",
    )

    specs = [
        ("MEAN_AOIS", "Mean AOIs per trial"),
        (
            "WEIGHTED_NOISE_PERCENT",
            "Noise [% of valid fixations]",
        ),
        (
            "PERCENT_ONE_AOI",
            "Trials with one AOI [%]",
        ),
        (
            "PERCENT_LARGEST_GE_80",
            "Trials with >=80% of fixations in one AOI [%]",
        ),
    ]

    labels = [
        "DBSCAN\n20/2",
        "Complete\n50 px",
        "Complete\n60 px",
        "Average\n40 px",
    ]

    for ax, (column, title) in zip(axes.flat, specs):

        values = d[column].to_numpy(dtype=float)
        bars = ax.bar(range(len(d)), values)

        ax.set_xticks(range(len(d)), labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        for bar, val in zip(bars, values):
            if np.isfinite(val):
                ax.annotate(
                    f"{val:.1f}",
                    (
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                    ),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )

        upper = (
            max(values) * 1.20
            if np.isfinite(values).any() and max(values) > 0
            else 1
        )
        ax.set_ylim(0, upper)

    fig.suptitle(
        "AOI comparison: all analyzed trials"
    )

    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_by_bin(
    by_bin: pd.DataFrame,
    path: Path,
) -> None:

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
        layout="constrained",
    )

    bins = ["01-05", "06-15", "16-30", "31+"]

    plots = [
        (
            axes[0],
            "MEAN_AOIS",
            "Mean AOIs per trial",
        ),
        (
            axes[1],
            "PERCENT_LARGEST_GE_80",
            "Trials with dominant cluster >=80% [%]",
        ),
    ]

    for ax, metric, title in plots:

        x = np.arange(len(bins))
        width = 0.19

        for j, name in enumerate(METHOD_ORDER):

            part = (
                by_bin.loc[by_bin["METHOD"].eq(name)]
                .set_index("FIXATION_BIN")
            )

            values = (
                part.reindex(bins)[metric]
                .to_numpy(dtype=float)
            )

            ax.bar(
                x + (j - 1.5) * width,
                values,
                width,
                label=name.replace("_", " "),
            )

        ax.set_xticks(x, bins)
        ax.set_xlabel("Number of fixations in trial")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=8,
    )

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Compare AOI detection algorithms"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output"),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("aoi_method_comparison_all"),
    )

    parser.add_argument(
        "--participants",
        nargs="+",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    files = sorted(
        args.input_dir.glob(
            "[0-9][0-9]/[0-9][0-9]_fixations.csv"
        )
    )

    files = [
        p for p in files
        if p.stem == f"{p.parent.name}_fixations"
    ]

    if args.participants is not None:

        selected = {
            f"{p:02d}" for p in args.participants
        }

        found = {
            p.parent.name for p in files
        }

        missing = sorted(selected - found)

        if missing:
            parser.error(
                f"Missing participant fixation files: {missing}"
            )

        files = [
            p for p in files
            if p.parent.name in selected
        ]

    if not files:
        parser.error(
            f"No fixation CSV files found in {args.input_dir}"
        )

    rows = []

    for path in files:

        pid = path.parent.name
        df = pd.read_csv(path)

        required = {
            "TRIAL_INDEX",
            "FIXATION_X",
            "FIXATION_Y",
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{path} missing columns: {sorted(missing)}"
            )

        df["TRIAL_INDEX"] = pd.to_numeric(
            df["TRIAL_INDEX"],
            errors="coerce",
        )

        if df["TRIAL_INDEX"].isna().any():
            raise ValueError(
                f"Invalid TRIAL_INDEX values in {path}"
            )

        df["PARTICIPANT_ID"] = pid

        print(
            f"Participant {pid}: "
            f"{df['TRIAL_INDEX'].nunique()} trials",
            flush=True,
        )

        for trial, trial_df in df.groupby(
            "TRIAL_INDEX",
            sort=True,
        ):

            trial_df = trial_df.reset_index(drop=True)
            n_fix = len(trial_df)

            if (
                "TrialTextShown" in trial_df
                and trial_df["TrialTextShown"].notna().any()
            ):
                stimulus = str(
                    trial_df["TrialTextShown"]
                    .dropna()
                    .iloc[0]
                )
            else:
                stimulus = ""

            outcomes = {}
            valid_masks = {}

            for name, kind, params in SETTINGS:

                if kind == "dbscan":
                    labelled, summary = detect_aois_dbscan(
                        trial_df, **params
                    )
                else:
                    labelled, summary = (
                        detect_aois_agglomerative(
                            trial_df, **params
                        )
                    )

                outcomes[name] = (
                    labelled["AOI_ID"]
                    .to_numpy(dtype=int)
                )

                valid_masks[name] = (
                    labelled["AOI_STATUS"]
                    .ne("invalid")
                    .to_numpy(dtype=bool)
                )

                measures = measure_result(
                    labelled, summary
                )

                rows.append({
                    "PARTICIPANT_ID": pid,
                    "TRIAL_INDEX": trial,
                    "STIMULUS": stimulus,
                    "CATEGORY": (
                        categorize_stimulus(stimulus)
                        if stimulus else "Unknown"
                    ),
                    "FIXATION_BIN": fixation_bin(n_fix),
                    "METHOD": name,
                    **measures,
                })

            ref = outcomes["DBSCAN_20_2"]
            mask = valid_masks["DBSCAN_20_2"]

            if not all(
                np.array_equal(mask, m)
                for m in valid_masks.values()
            ):
                raise RuntimeError(
                    "Methods disagreed about valid fixation rows"
                )

            current_rows = rows[-len(SETTINGS):]
            dbscan_aoi_count = current_rows[0]["N_AOIS"]

            for row in current_rows:

                row["AOI_DELTA_VS_DBSCAN"] = (
                    row["N_AOIS"] - dbscan_aoi_count
                )

                if (
                    row["METHOD"] == "DBSCAN_20_2"
                    or mask.sum() < 2
                ):
                    row["ARI_VS_DBSCAN"] = np.nan
                else:
                    row["ARI_VS_DBSCAN"] = (
                        adjusted_rand_score(
                            ref[mask],
                            outcomes[row["METHOD"]][mask],
                        )
                    )

    per_trial = pd.DataFrame(rows)

    by_participant = aggregate(
        per_trial,
        ["PARTICIPANT_ID", "METHOD"],
    )

    by_category = aggregate(
        per_trial,
        ["CATEGORY", "METHOD"],
    )

    by_bin = aggregate(
        per_trial,
        ["FIXATION_BIN", "METHOD"],
    )

    overall = aggregate(
        per_trial,
        ["METHOD"],
    )

    overall.insert(
        1,
        "N_PARTICIPANTS",
        per_trial["PARTICIPANT_ID"].nunique(),
    )

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "per_trial_comparison.csv": per_trial,
        "per_participant_comparison.csv": by_participant,
        "by_stimulus_category.csv": by_category,
        "by_fixation_count.csv": by_bin,
        "overall_comparison.csv": overall,
    }

    for filename, table in outputs.items():

        target = args.out_dir / filename

        table.to_csv(
            target,
            index=False,
            float_format="%.6f",
        )

        print(f"Saved {target}")

    plot_overall(
        overall,
        args.out_dir / "overall_comparison.png",
    )

    plot_by_bin(
        by_bin,
        args.out_dir / "comparison_by_fixation_count.png",
    )

    print("\nOverall results:")

    print(
        overall[
            [
                "METHOD",
                "N_TRIALS",
                "MEAN_AOIS",
                "WEIGHTED_NOISE_PERCENT",
                "PERCENT_ONE_AOI",
                "PERCENT_LARGEST_GE_80",
                "MEDIAN_ARI_VS_DBSCAN",
            ]
        ].to_string(
            index=False,
            float_format=lambda v: f"{v:.2f}",
        )
    )

    print(
        "\nARI measures agreement with DBSCAN, "
        "not AOI accuracy."
    )

    print(
        "Agglomerative noise is caused by "
        "min_cluster_size=2 postprocessing."
    )


if __name__ == "__main__":
    main()
