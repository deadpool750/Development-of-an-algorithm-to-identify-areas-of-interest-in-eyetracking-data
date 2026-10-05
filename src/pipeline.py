from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    OUTPUT_DIR,
    DISPERSION_THRESHOLD,
    MIN_FIXATION_DURATION_MS,
)

from src.loader import load_raw_eyetracking_file
from src.preprocessing import preprocess_gaze_data
from src.fixations import detect_fixations_idt
from src.metrics import (
    calculate_fixation_error,
    print_preprocessing_report,
    print_error_report,
)
from src.visualization import plot_trial


def process_single_file(input_file: Path) -> dict:
    """
    Runs the complete preprocessing and fixation
    detection pipeline for one participant file.
    """

    participant_id = input_file.stem

    participant_output_dir = (
        OUTPUT_DIR / participant_id
    )

    participant_output_dir.mkdir(exist_ok=True)

    print()
    print("=" * 60)
    print(f"Processing file: {input_file}")
    print(f"Participant ID: {participant_id}")
    print("=" * 60)

    # 1. Load
    raw_df = load_raw_eyetracking_file(input_file)

    # 2. Preprocess
    clean_df = preprocess_gaze_data(raw_df)

    # 3. Detect fixations
    fixations_df, samples_with_fixation_df = (
        detect_fixations_idt(
            clean_df,
            dispersion_threshold=DISPERSION_THRESHOLD,
            min_duration_ms=MIN_FIXATION_DURATION_MS,
        )
    )

    # 4. Calculate metrics
    samples_error_df, fixation_error_df = (
        calculate_fixation_error(
            samples_with_fixation_df
        )
    )

    # 5. Save results
    clean_df.to_csv(
        participant_output_dir
        / f"{participant_id}_clean_samples.csv",
        index=False
    )

    fixations_df.to_csv(
        participant_output_dir
        / f"{participant_id}_fixations.csv",
        index=False
    )

    samples_error_df.to_csv(
        participant_output_dir
        / f"{participant_id}_samples_with_fixation_error.csv",
        index=False
    )

    fixation_error_df.to_csv(
        participant_output_dir
        / f"{participant_id}_fixation_error_summary.csv",
        index=False
    )

    # 6. Reports
    print_preprocessing_report(
        raw_df,
        clean_df,
        fixations_df
    )

    print_error_report(
        samples_error_df,
        fixation_error_df
    )

    # 7. Visualization
    first_trial = clean_df["TRIAL_INDEX"].min()

    plot_trial(
        clean_df,
        fixations_df,
        samples_error_df,
        fixation_error_df,
        first_trial,
        participant_output_dir
    )

    # 8. Summary
    summary = {
        "PARTICIPANT_ID": participant_id,
        "FILE_NAME": input_file.name,

        "RAW_SAMPLES": len(raw_df),

        "VALID_SAMPLES": len(clean_df),

        "INVALID_SAMPLES": (
            len(raw_df) - len(clean_df)
        ),

        "VALID_SAMPLE_PERCENTAGE": (
            len(clean_df) / len(raw_df) * 100
            if len(raw_df) > 0
            else np.nan
        ),

        "NUMBER_OF_TRIALS": (
            clean_df["TRIAL_INDEX"].nunique()
        ),

        "NUMBER_OF_FIXATIONS": len(fixations_df),

        "MEAN_FIXATION_DURATION_MS": (
            fixations_df["DURATION_MS"].mean()
            if not fixations_df.empty
            else np.nan
        ),

        "MEDIAN_FIXATION_DURATION_MS": (
            fixations_df["DURATION_MS"].median()
            if not fixations_df.empty
            else np.nan
        ),

        "MEAN_SAMPLE_DISTANCE_PX": (
            samples_error_df[
                "DISTANCE_TO_FIXATION_PX"
            ].mean()
            if not samples_error_df.empty
            else np.nan
        ),

        "MEAN_SAMPLE_PERCENTAGE_ERROR": (
            samples_error_df[
                "PERCENTAGE_ERROR"
            ].mean()
            if not samples_error_df.empty
            else np.nan
        ),

        "MEAN_FIXATION_DISTANCE_PX": (
            fixation_error_df[
                "MEAN_DISTANCE_PX"
            ].mean()
            if not fixation_error_df.empty
            else np.nan
        ),

        "MEAN_FIXATION_PERCENTAGE_ERROR": (
            fixation_error_df[
                "MEAN_PERCENTAGE_ERROR"
            ].mean()
            if not fixation_error_df.empty
            else np.nan
        ),
    }

    return summary


def process_all_participants() -> None:
    """
    Finds and processes all participant files.
    """

    input_files = sorted(
        DATA_DIR.glob("[0-9][0-9].txt")
    )

    if not input_files:
        print(
            "No participant files found "
            "in the data folder."
        )
        return

    all_summaries = []

    for input_file in input_files:

        try:

            summary = process_single_file(
                input_file
            )

            all_summaries.append(summary)

        except Exception as error:

            print()
            print(
                f"Error while processing "
                f"{input_file.name}: {error}"
            )

            all_summaries.append({
                "PARTICIPANT_ID": input_file.stem,
                "FILE_NAME": input_file.name,
                "ERROR": str(error),
            })

    summary_df = pd.DataFrame(
        all_summaries
    )

    summary_output_path = (
        OUTPUT_DIR
        / "all_participants_summary.csv"
    )

    summary_df.to_csv(
        summary_output_path,
        index=False
    )

    print()
    print("=" * 60)
    print("Processing finished.")
    print(
        f"Summary saved to: "
        f"{summary_output_path}"
    )
    print("=" * 60)

    print(summary_df)