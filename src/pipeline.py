import argparse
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
    calculate_category_summary,
    print_preprocessing_report,
    print_error_report,
)
from src.visualization import (
    plot_trial,
    plot_participant_violin,
    plot_trial_error_violins,
)


def process_single_file(
    input_file: Path,
    generate_html: bool = False
) -> tuple[dict, pd.DataFrame]:
    """
    Processes one participant.

    Args:
        input_file: Path to the raw data file.
        generate_html: If True, generates interactive HTML plots for trial 1.

    Returns:
        summary: Dictionary with single-row summary statistics.
        category_summary_df: DataFrame with category statistics for this participant.
    """

    participant_id = input_file.stem

    participant_output_dir = (
        OUTPUT_DIR / participant_id
    )

    participant_output_dir.mkdir(
        exist_ok=True
    )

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

    if not category_summary_df.empty:
        category_summary_df.to_csv(
            participant_output_dir
            / f"{participant_id}_category_summary.csv",
            index=False
        )

    # 6. Print reports
    print_preprocessing_report(
        raw_df,
        clean_df,
        fixations_df
    )

    print_error_report(
        samples_error_df,
        fixation_error_df
    )

    # 7. Create visualization for first trial (wykonywane tylko gdy generate_html=True)
    if generate_html and not clean_df.empty:
        print("Generowanie wykresów HTML dla pierwszego trialu...")
        first_trial = clean_df["TRIAL_INDEX"].min()

        plot_trial(
            clean_df,
            fixations_df,
            samples_error_df,
            fixation_error_df,
            first_trial,
            participant_output_dir
        )

        plot_trial_error_violins(
            samples_error_df,
            fixation_error_df,
            first_trial,
            participant_output_dir
        )

    # 8. Create ONE summary row for this participant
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
            if not clean_df.empty
            else 0
        ),

        "NUMBER_OF_FIXATIONS": len(fixations_df),

        # Median fixation duration
        "MEDIAN_FIXATION_DURATION_MS": (
            fixations_df["DURATION_MS"].median()
            if not fixations_df.empty
            else np.nan
        ),

        # Median sample distance
        "MEDIAN_SAMPLE_DISTANCE_PX": (
            samples_error_df["DISTANCE_TO_FIXATION_PX"].median()
            if not samples_error_df.empty
            else np.nan
        ),

        # Median sample error
        "MEDIAN_SAMPLE_PERCENTAGE_ERROR": (
            samples_error_df["PERCENTAGE_ERROR"].median()
            if not samples_error_df.empty
            else np.nan
        ),

        # Median fixation distance
        "MEDIAN_FIXATION_DISTANCE_PX": (
            fixation_error_df["MEDIAN_DISTANCE_PX"].median()
            if not fixation_error_df.empty
            else np.nan
        ),

        # Median fixation error
        "MEDIAN_FIXATION_PERCENTAGE_ERROR": (
            fixation_error_df["MEDIAN_PERCENTAGE_ERROR"].median()
            if not fixation_error_df.empty
            else np.nan
        ),
    }

    return summary, category_summary_df


def process_all_participants(generate_html: bool = False) -> None:
    """
    Processes all participant files and creates
    summary tables across all participants.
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
    all_category_summaries = []

    for input_file in input_files:

        try:
            summary, category_summary_df = process_single_file(
                input_file,
                generate_html=generate_html
            )
            all_summaries.append(summary)

            if not category_summary_df.empty:
                all_category_summaries.append(category_summary_df)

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

    # Create participant summary table
    summary_df = pd.DataFrame(all_summaries)

    summary_output_path = (
        OUTPUT_DIR / "all_participants_summary.csv"
    )

    summary_df.to_csv(
        summary_output_path,
        index=False
    )

    # Save aggregated category summary across all participants
    if all_category_summaries:
        combined_category_df = pd.concat(all_category_summaries, ignore_index=True)
        combined_category_path = OUTPUT_DIR / "all_participants_category_summary.csv"
        combined_category_df.to_csv(combined_category_path, index=False)
        print(f"Combined category summary saved to: {combined_category_path}")

    print()
    print("=" * 60)
    print("Processing finished.")
    print(f"Summary saved to: {summary_output_path}")
    print("=" * 60)

    print()
    print("Participant summary:")
    print()

    print(summary_df.to_string(index=False))

    # Participant comparison violin charts
    plot_participant_violin(
        summary_df,
        OUTPUT_DIR
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline przetwarzania danych okulograficznych"
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Generuje interaktywne pliki HTML z wizualizacją pierwszego trialu (wolniejsze execution)."
    )

    args = parser.parse_args()

    process_all_participants(generate_html=args.html)