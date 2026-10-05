import numpy as np
import pandas as pd

from config import SCREEN_WIDTH, SCREEN_HEIGHT


def preprocess_gaze_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesses raw gaze data:

    - converts selected columns to numeric values,
    - removes invalid gaze samples,
    - creates one unified gaze position from left and right eye data,
    - keeps only samples inside the screen area.
    """

    numeric_columns = [
        "TIMESTAMP",
        "TRIAL_INDEX",
        "LEFT_GAZE_X",
        "LEFT_GAZE_Y",
        "LEFT_PUPIL_SIZE",
        "RIGHT_GAZE_X",
        "RIGHT_GAZE_Y",
        "RIGHT_PUPIL_SIZE",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.sort_values(
        ["TRIAL_INDEX", "TIMESTAMP"]
    ).reset_index(drop=True)

    left_valid = (
        df["LEFT_GAZE_X"].between(0, SCREEN_WIDTH)
        & df["LEFT_GAZE_Y"].between(0, SCREEN_HEIGHT)
    )

    right_valid = (
        df["RIGHT_GAZE_X"].between(0, SCREEN_WIDTH)
        & df["RIGHT_GAZE_Y"].between(0, SCREEN_HEIGHT)
    )

    df["LEFT_VALID"] = left_valid
    df["RIGHT_VALID"] = right_valid

    df["GAZE_X"] = np.nan
    df["GAZE_Y"] = np.nan

    both_valid = left_valid & right_valid
    only_left_valid = left_valid & ~right_valid
    only_right_valid = right_valid & ~left_valid

    # Both eyes valid → average them
    df.loc[both_valid, "GAZE_X"] = (
        df.loc[both_valid, "LEFT_GAZE_X"]
        + df.loc[both_valid, "RIGHT_GAZE_X"]
    ) / 2

    df.loc[both_valid, "GAZE_Y"] = (
        df.loc[both_valid, "LEFT_GAZE_Y"]
        + df.loc[both_valid, "RIGHT_GAZE_Y"]
    ) / 2

    # Only left eye valid
    df.loc[only_left_valid, "GAZE_X"] = (
        df.loc[only_left_valid, "LEFT_GAZE_X"]
    )

    df.loc[only_left_valid, "GAZE_Y"] = (
        df.loc[only_left_valid, "LEFT_GAZE_Y"]
    )

    # Only right eye valid
    df.loc[only_right_valid, "GAZE_X"] = (
        df.loc[only_right_valid, "RIGHT_GAZE_X"]
    )

    df.loc[only_right_valid, "GAZE_Y"] = (
        df.loc[only_right_valid, "RIGHT_GAZE_Y"]
    )

    df["VALID_SAMPLE"] = (
        df["GAZE_X"].notna()
        & df["GAZE_Y"].notna()
    )

    clean_df = df[df["VALID_SAMPLE"]].copy()

    clean_df["TIME_FROM_TRIAL_START"] = (
        clean_df["TIMESTAMP"]
        - clean_df.groupby("TRIAL_INDEX")["TIMESTAMP"].transform("min")
    )

    return clean_df