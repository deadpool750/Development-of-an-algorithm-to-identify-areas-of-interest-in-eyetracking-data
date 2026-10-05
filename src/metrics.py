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
    """

    df = samples_with_fixation_df.copy()

    df["DISTANCE_TO_FIXATION_PX"] = np.sqrt(
        (df["GAZE_X"] - df["FIXATION_X"]) ** 2
        + (df["GAZE_Y"] - df["FIXATION_Y"]) ** 2
    )

    df["PERCENTAGE_ERROR"] = (
        df["DISTANCE_TO_FIXATION_PX"]
        / SCREEN_DIAGONAL
    ) * 100

    fixation_error_df = (
        df.groupby("FIXATION_ID")
        .agg(
            TRIAL_INDEX=("TRIAL_INDEX", "first"),
            TrialTextShown=("TrialTextShown", "first"),
            FIXATION_X=("FIXATION_X", "first"),
            FIXATION_Y=("FIXATION_Y", "first"),
            N_SAMPLES=("GAZE_X", "count"),
            MEAN_DISTANCE_PX=("DISTANCE_TO_FIXATION_PX", "mean"),
            MAX_DISTANCE_PX=("DISTANCE_TO_FIXATION_PX", "max"),
            MEAN_PERCENTAGE_ERROR=("PERCENTAGE_ERROR", "mean"),
            MAX_PERCENTAGE_ERROR=("PERCENTAGE_ERROR", "max"),
        )
        .reset_index()
    )

    return df, fixation_error_df

def print_preprocessing_report(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    fixations_df: pd.DataFrame
) -> None:

    total_samples = len(raw_df)
    valid_samples = len(clean_df)
    invalid_samples = total_samples - valid_samples

    print("Preprocessing data report")
    print(f"Total raw samples:       {total_samples}")
    print(f"Valid samples:           {valid_samples}")
    print(f"Invalid samples removed: {invalid_samples}")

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
        print(fixations_df["DURATION_MS"].describe())


def print_error_report(
    samples_error_df: pd.DataFrame,
    fixation_error_df: pd.DataFrame
) -> None:

    print()
    print("--------FIXATION ERROR REPORT--------")
    print(f"Screen diagonal: {SCREEN_DIAGONAL:.2f} px")
    print()

    print("Sample-level distance statistics: (how many pixels each individual gaze dot strayed from the center of its fixation)")
    print(
        samples_error_df[
            "DISTANCE_TO_FIXATION_PX"
        ].describe()
    )

    print()

    print("Sample-level percentage error statistics: (each gaze dot's distance from the center as a percentage of the total screen size)")
    print(
        samples_error_df[
            "PERCENTAGE_ERROR"
        ].describe()
    )

    print()

    print("Fixation-level mean distance statistics: (average pixel wobble due to eye movement or drift during each complete fixation look)")
    print(
        fixation_error_df[
            "MEAN_DISTANCE_PX"
        ].describe()
    )

    print()

    print("Fixation-level mean percentage error statistics: (average wobble of each complete fixation look relative to the screen size)")
    print(
        fixation_error_df[
            "MEAN_PERCENTAGE_ERROR"
        ].describe()
    )