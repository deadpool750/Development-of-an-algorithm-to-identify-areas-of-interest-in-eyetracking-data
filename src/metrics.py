import numpy as np
import pandas as pd

from config import SCREEN_DIAGONAL


def calculate_fixation_error(
    samples_with_fixation_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculates the distance between each gaze sample
    and the center of its fixation.

    Percentage error is calculated relative
    to the screen diagonal.

    Returns:
        samples_error_df:
            Individual gaze samples with error values.

        fixation_error_df:
            One row per fixation with aggregated error statistics.
    """

    df = samples_with_fixation_df.copy()

    if df.empty:
        return df, pd.DataFrame()

    # Distance between gaze sample and fixation center
    df["DISTANCE_TO_FIXATION_PX"] = np.sqrt(
        (df["GAZE_X"] - df["FIXATION_X"]) ** 2
        + (df["GAZE_Y"] - df["FIXATION_Y"]) ** 2
    )

    # Distance expressed as percentage of screen diagonal
    df["PERCENTAGE_ERROR"] = (
        df["DISTANCE_TO_FIXATION_PX"]
        / SCREEN_DIAGONAL
    ) * 100

    # Aggregation mapping
    agg_kwargs = {
        "TRIAL_INDEX": ("TRIAL_INDEX", "first"),
        "TrialTextShown": ("TrialTextShown", "first"),
        "FIXATION_X": ("FIXATION_X", "first"),
        "FIXATION_Y": ("FIXATION_Y", "first"),
        "N_SAMPLES": ("GAZE_X", "count"),

        # Median not mean
        "MEDIAN_DISTANCE_PX": (
            "DISTANCE_TO_FIXATION_PX",
            "median"
        ),

        "MAX_DISTANCE_PX": (
            "DISTANCE_TO_FIXATION_PX",
            "max"
        ),

        "MEDIAN_PERCENTAGE_ERROR": (
            "PERCENTAGE_ERROR",
            "median"
        ),

        "MAX_PERCENTAGE_ERROR": (
            "PERCENTAGE_ERROR",
            "max"
        ),
    }

    # Pass CATEGORY metadata if present
    if "CATEGORY" in df.columns:
        agg_kwargs["CATEGORY"] = ("CATEGORY", "first")

    # One row per fixation
    fixation_error_df = (
        df.groupby("FIXATION_ID")
        .agg(**agg_kwargs)
        .reset_index()
    )

    return df, fixation_error_df


def calculate_category_summary(
    fixation_error_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregates fixation error statistics across the stimulus categories.
    """
    if fixation_error_df.empty or "CATEGORY" not in fixation_error_df.columns:
        return pd.DataFrame()

    category_summary = (
        fixation_error_df.groupby("CATEGORY")
        .agg(
            N_FIXATIONS=("FIXATION_ID", "count"),
            MEDIAN_DISTANCE_PX=("MEDIAN_DISTANCE_PX", "median"),
            MEDIAN_PERCENTAGE_ERROR=("MEDIAN_PERCENTAGE_ERROR", "median"),
            MAX_DISTANCE_PX=("MAX_DISTANCE_PX", "max"),
        )
        .reset_index()
    )

    return category_summary


def print_preprocessing_report(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    fixations_df: pd.DataFrame
) -> None:

    total_samples = len(raw_df)
    valid_samples = len(clean_df)
    invalid_samples = total_samples - valid_samples

    print()
    print("Preprocessing data report")
    print("-------------------------")

    print(
        f"Total raw samples:       {total_samples}"
    )

    print(
        f"Valid samples:           {valid_samples}"
    )

    print(
        f"Invalid samples removed: {invalid_samples}"
    )

    if total_samples > 0:
        print(
            f"Valid sample percentage: "
            f"{valid_samples / total_samples * 100:.2f}%"
        )

    print()

    print(
        f"Number of trials: "
        f"{clean_df['TRIAL_INDEX'].nunique()}"
    )

    print(
        f"Number of fixations: "
        f"{len(fixations_df)}"
    )

    if not fixations_df.empty:

        print()
        print("Fixation duration statistics:")
        print(
            fixations_df["DURATION_MS"].describe()
        )


def print_error_report(
    samples_error_df: pd.DataFrame,
    fixation_error_df: pd.DataFrame
) -> None:

    if samples_error_df.empty:
        print()
        print("No fixation error data available.")
        return

    print()
    print("-----FIXATION ERROR STATISTICS-----")

    print(
        f"Screen diagonal: "
        f"{SCREEN_DIAGONAL:.2f} px"
    )

    print()

    print("Sample-level distance to fixation center statistics: \n"
          "How far away from the assigned fixation was each point")

    print(
        samples_error_df[
            "DISTANCE_TO_FIXATION_PX"
        ].describe()
    )

    print()

    print("Sample-level percentage error compared with screen diagonal statistics:")

    print(
        samples_error_df[
            "PERCENTAGE_ERROR"
        ].describe()
    )

    if not fixation_error_df.empty:

        print()

        print(
            "Fixation-level distance to fixation center statistics: \n"
            "Based on medians calculated from each fixation\n"
            "Fixation stability"
        )

        print(
            fixation_error_df[
                "MEDIAN_DISTANCE_PX"
            ].describe()
        )

        print()

        print(
            "Fixation-level percentage error statistics: \n"
            "Compared with screen diagonal"
        )

        print(
            fixation_error_df[
                "MEDIAN_PERCENTAGE_ERROR"
            ].describe()
        )