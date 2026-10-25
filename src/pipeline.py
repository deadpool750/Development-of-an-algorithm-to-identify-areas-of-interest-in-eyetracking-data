import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import config

from config import (
    DATA_DIR,
    OUTPUT_DIR,
    DISPERSION_THRESHOLD,
    MIN_FIXATION_DURATION_MS,
)

from src.loader import load_raw_eyetracking_file
from src.preprocessing import preprocess_gaze_data
from src.fixations import detect_fixations_idt
from config import AOI_METHOD
from src.aoi.runner import (
    run_aoi_detection,
    resolve_aoi_parameters,
    AVAILABLE_AOI_METHODS,
)
from src.metrics import (
    calculate_fixation_error,
    calculate_category_summary,
    print_preprocessing_report,
    print_error_report,
)
from src.visualization import (
    plot_trial,
    plot_participant_violin,
    plot_trial_error_violins,
)



def save_participant_aoi(
    fixations_df: pd.DataFrame,
    participant_id: str,
    *,
    method: str = AOI_METHOD,
    aoi_parameters: dict | None = None,
) -> dict:
    """Detect and save AOIs without mutating the original I-DT fixation table.

    Saving a method's results separately prevents collisions with the original
    <participant>_fixations.csv and future AOI clustering algorithms.
    """
    import json
    import sklearn

    participant_id = str(participant_id)
    selected = method.strip().lower()
    effective_params = resolve_aoi_parameters(selected, aoi_parameters)

    # The original fixation CSV stays unchanged. An ID is added only to the
    # dedicated AOI input/output so results from participants cannot collide.
    aoi_input = fixations_df.copy(deep=True)
    aoi_input["PARTICIPANT_ID"] = participant_id
    labelled, summary = run_aoi_detection(
        aoi_input, method=selected, **effective_params
    )

    aoi_dir = OUTPUT_DIR / participant_id / "aoi"
    aoi_dir.mkdir(parents=True, exist_ok=True)
    labelled_path = aoi_dir / f"{selected}_fixations.csv"
    summary_path = aoi_dir / f"{selected}_summary.csv"
    metadata_path = aoi_dir / f"{selected}_metadata.json"

    labelled.to_csv(labelled_path, index=False)
    summary.to_csv(summary_path, index=False)

    valid_count = int(labelled["AOI_STATUS"].ne("invalid").sum())
    noise_count = int(labelled["AOI_STATUS"].eq("noise").sum())
    clustered_count = int(labelled["AOI_STATUS"].eq("cluster").sum())
    trials_with_fixations = int(labelled["TRIAL_INDEX"].nunique(dropna=True))
    trials_with_aoi = int(summary["TRIAL_INDEX"].nunique(dropna=True))
    metadata = {
        "participant_id": participant_id,
        "method": selected,
        "parameters": effective_params,
        "scikit_learn_version": sklearn.__version__,
        "n_fixations": int(len(labelled)),
        "n_valid_fixations": valid_count,
        "n_clustered_fixations": clustered_count,
        "n_noise_fixations": noise_count,
        "n_aoi_clusters": int(len(summary)),
        "n_trials_with_fixations": trials_with_fixations,
        "n_trials_with_aoi": trials_with_aoi,
        "n_trials_without_aoi_among_trials_with_fixations": (
            trials_with_fixations - trials_with_aoi
        ),
        "aoi_fixations_file": labelled_path.name,
        "aoi_summary_file": summary_path.name,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Saved AOI fixations: {labelled_path}")
    print(f"Saved AOI summary: {summary_path}")
    print(f"Saved AOI metadata: {metadata_path}")

    return {
        "AOI_METHOD": selected,
        "AOI_N_CLUSTERS": int(len(summary)),
        "AOI_N_CLUSTERED_FIXATIONS": clustered_count,
        "AOI_N_NOISE_FIXATIONS": noise_count,
        "AOI_NOISE_PERCENT_VALID": (
            100 * noise_count / valid_count if valid_count else float("nan")
        ),
        "AOI_N_TRIALS_WITHOUT_AOI": trials_with_fixations - trials_with_aoi,
    }


def process_aoi_from_saved_fixations(
    participant_id: str,
    *,
    method: str = AOI_METHOD,
    aoi_parameters: dict | None = None,
) -> dict:
    """Re-run AOI detection from output/XX/XX_fixations.csv; do not re-run I-DT."""
    pid = str(participant_id)
    csv_path = OUTPUT_DIR / pid / f"{pid}_fixations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"I-DT fixations file not found: {csv_path}")
    fixations_df = pd.read_csv(csv_path)
    print(f"Loading previously detected fixations: {csv_path}")
    return save_participant_aoi(
        fixations_df, pid, method=method, aoi_parameters=aoi_parameters
    )


def process_single_file(
    input_file: Path,
    generate_html: bool = False,
    aoi_method: str | None = AOI_METHOD,
    aoi_parameters: dict | None = None,
) -> tuple[dict, pd.DataFrame, dict]:
    """
    Processes one participant.

    Args:
        input_file: Path to the raw data file.
        generate_html: If True, generates interactive HTML plots for trial 1.
        aoi_method: AOI method to run (currently 'dbscan'); None disables AOI.
        aoi_parameters: Optional method-specific parameter overrides.

    Returns:
        summary: Dictionary with single-row summary statistics.
        category_summary_df: DataFrame with category statistics for this participant.
        fixation_summary: Dictionary with fixation-only summary statistics.
    """

    participant_id = input_file.stem

    participant_output_dir = OUTPUT_DIR / participant_id
    participant_output_dir.mkdir(exist_ok=True)

    print()
    print("=" * 60)
    print(f"Processing file: {input_file}")
    print(f"Participant ID: {participant_id}")
    print("=" * 60)

    # 1. Load raw data
    raw_df = load_raw_eyetracking_file(input_file)

    # 2. Preprocess (includes category mapping)
    clean_df = preprocess_gaze_data(raw_df)

    # 3. Detect fixations
    fixations_df, samples_with_fixation_df = detect_fixations_idt(
        clean_df,
        dispersion_threshold=DISPERSION_THRESHOLD,
        min_duration_ms=MIN_FIXATION_DURATION_MS,
        max_sample_gap_ms=getattr(config, "MAX_SAMPLE_GAP_MS", 20.0),
    )

    # 4. Calculate fixation error and category summary
    samples_error_df, fixation_error_df = calculate_fixation_error(
        samples_with_fixation_df
    )

    category_summary_df = calculate_category_summary(fixation_error_df)

    if not category_summary_df.empty:
        category_summary_df.insert(0, "PARTICIPANT_ID", participant_id)

    # 5. Save participant data
    clean_df.to_csv(
        participant_output_dir / f"{participant_id}_clean_samples.csv",
        index=False
    )

    fixations_df.to_csv(
        participant_output_dir / f"{participant_id}_fixations.csv",
        index=False
    )

    samples_error_df.to_csv(
        participant_output_dir / f"{participant_id}_samples_with_fixation_error.csv",
        index=False
    )

    fixation_error_df.to_csv(
        participant_output_dir / f"{participant_id}_fixation_error_summary.csv",
        index=False
    )

    if not category_summary_df.empty:
        category_summary_df.to_csv(
            participant_output_dir / f"{participant_id}_category_summary.csv",
            index=False
        )

    # 6. Detect AOIs, separately from the existing I-DT files.
    aoi_stats = {}
    if aoi_method is not None:
        aoi_stats = save_participant_aoi(
            fixations_df,
            participant_id,
            method=aoi_method,
            aoi_parameters=aoi_parameters,
        )

    # 7. Print reports
    print_preprocessing_report(raw_df, clean_df, fixations_df)
    print_error_report(samples_error_df, fixation_error_df)

    # 8. Create visualization for first trial (executed only if generate_html=True)
    if generate_html and not clean_df.empty:
        print("Generating HTML plots for the first trial...")
        first_trial = clean_df["TRIAL_INDEX"].min()

        plot_trial(
            clean_df,
            fixations_df,
            samples_error_df,
            fixation_error_df,
            first_trial,
            participant_output_dir,
            participant_id=participant_id
        )

        plot_trial_error_violins(
            samples_error_df,
            fixation_error_df,
            first_trial,
            participant_output_dir,
            participant_id=participant_id
        )

    # 9. Create ONE summary row for this participant
    summary = {
        "PARTICIPANT_ID": participant_id,
        "FILE_NAME": input_file.name,
        "RAW_SAMPLES": len(raw_df),
        "VALID_SAMPLES": len(clean_df),
        "INVALID_SAMPLES": len(raw_df) - len(clean_df),
        "VALID_SAMPLE_PERCENTAGE": (
            len(clean_df) / len(raw_df) * 100 if len(raw_df) > 0 else np.nan
        ),
        "NUMBER_OF_TRIALS": (
            clean_df["TRIAL_INDEX"].nunique() if not clean_df.empty else 0
        ),
        "NUMBER_OF_FIXATIONS": len(fixations_df),
        "MEDIAN_FIXATION_DURATION_MS": (
            fixations_df["DURATION_MS"].median() if not fixations_df.empty else np.nan
        ),
        "MEDIAN_SAMPLE_DISTANCE_PX": (
            samples_error_df["DISTANCE_TO_FIXATION_PX"].median()
            if not samples_error_df.empty
            else np.nan
        ),
        "MEDIAN_SAMPLE_PERCENTAGE_ERROR": (
            samples_error_df["PERCENTAGE_ERROR"].median()
            if not samples_error_df.empty
            else np.nan
        ),
        "MEDIAN_FIXATION_DISTANCE_PX": (
            fixation_error_df["MEDIAN_DISTANCE_PX"].median()
            if not fixation_error_df.empty
            else np.nan
        ),
        "MEDIAN_FIXATION_PERCENTAGE_ERROR": (
            fixation_error_df["MEDIAN_PERCENTAGE_ERROR"].median()
            if not fixation_error_df.empty
            else np.nan
        ),
    }

    # Keep the old participant metrics and add AOI metrics as extra columns.
    summary.update(aoi_stats)

    # 10. Create fixation-only summary statistics for this participant
    fixation_summary = {
        "PARTICIPANT_ID": participant_id,
        "N_FIXATIONS": len(fixation_error_df) if not fixation_error_df.empty else 0,
        "MEDIAN_DISTANCE_PX": (
            fixation_error_df["MEDIAN_DISTANCE_PX"].median()
            if not fixation_error_df.empty
            else np.nan
        ),
        "MEDIAN_PERCENTAGE_ERROR": (
            fixation_error_df["MEDIAN_PERCENTAGE_ERROR"].median()
            if not fixation_error_df.empty
            else np.nan
        ),
        "MAX_DISTANCE_PX": (
            fixation_error_df["MAX_DISTANCE_PX"].max()
            if not fixation_error_df.empty
            else np.nan
        ),
    }

    return summary, category_summary_df, fixation_summary


def process_all_participants(
    generate_html: bool = False,
    aoi_method: str | None = AOI_METHOD,
    aoi_parameters: dict | None = None,
) -> None:
    """
    Processes all participant files in parallel using CPU cores.
    """

    input_files = sorted(DATA_DIR.glob("[0-9][0-9].txt"))

    if not input_files:
        print("No participant files found in the data folder.")
        return

    # Detect available CPU cores (leave 1 core for the OS)
    cpu_cores = max(1, (os.cpu_count() or 4) - 1)
    print("=" * 60)
    print(f"Running parallel processing on {cpu_cores} CPU cores")
    print(f"Generating HTML: {generate_html}")
    print("=" * 60)

    all_summaries = []
    all_category_summaries = []
    all_fixation_summaries = []

    # Parallel execution over input files
    with ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        future_to_file = {
            executor.submit(
                process_single_file,
                input_file,
                generate_html,
                aoi_method,
                aoi_parameters,
            ): input_file
            for input_file in input_files
        }

        for future in as_completed(future_to_file):
            input_file = future_to_file[future]
            try:
                summary, category_summary_df, fixation_summary = future.result()
                all_summaries.append(summary)
                all_fixation_summaries.append(fixation_summary)

                if not category_summary_df.empty:
                    all_category_summaries.append(category_summary_df)

            except Exception as error:
                print()
                print(f"Error while processing {input_file.name}: {error}")

                all_summaries.append({
                    "PARTICIPANT_ID": input_file.stem,
                    "FILE_NAME": input_file.name,
                    "ERROR": str(error),
                })

    # Sort results by participant ID (threads finish out of order)
    all_summaries = sorted(
        all_summaries, key=lambda x: str(x.get("PARTICIPANT_ID", ""))
    )
    all_fixation_summaries = sorted(
        all_fixation_summaries, key=lambda x: str(x.get("PARTICIPANT_ID", ""))
    )

    # Create participant summary table
    summary_df = pd.DataFrame(all_summaries)

    summary_output_path = OUTPUT_DIR / "all_participants_summary.csv"
    summary_df.to_csv(summary_output_path, index=False)

    # Save fixation-only summary table
    if all_fixation_summaries:
        fixation_summary_df = pd.DataFrame(all_fixation_summaries)
        fixation_summary_path = OUTPUT_DIR / "all_participants_fixation_summary.csv"
        fixation_summary_df.to_csv(fixation_summary_path, index=False)
        print(f"Fixation-only summary saved to: {fixation_summary_path}")

    # Save aggregated category summary across all participants
    if all_category_summaries:
        combined_category_df = pd.concat(all_category_summaries, ignore_index=True)
        combined_category_df = combined_category_df.sort_values(
            ["PARTICIPANT_ID", "CATEGORY"]
        ).reset_index(drop=True)

        combined_category_path = OUTPUT_DIR / "all_participants_category_summary.csv"
        combined_category_df.to_csv(combined_category_path, index=False)
        print(f"Combined category summary saved to: {combined_category_path}")

    print()
    print("=" * 60)
    print("Processing finished.")
    print(f"Summary saved to: {summary_output_path}")
    print("=" * 60)

    # Participant comparison violin charts
    plot_participant_violin(summary_df, OUTPUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Eyetracking data processing pipeline"
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Generates interactive HTML plots for the first trial (slower execution)."
    )

    parser.add_argument(
        "--aoi-method",
        choices=[*AVAILABLE_AOI_METHODS, "none"],
        default=AOI_METHOD,
        help="AOI algorithm to run after I-DT (or none).",
    )
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--min-samples", type=int, default=None)
    args = parser.parse_args()
    method = None if args.aoi_method == "none" else args.aoi_method
    parameters = {
        k: v for k, v in {
            "eps_px": args.eps,
            "min_samples": args.min_samples,
        }.items() if v is not None
    }
    process_all_participants(
        generate_html=args.html,
        aoi_method=method,
        aoi_parameters=parameters,
    )