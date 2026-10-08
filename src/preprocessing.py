import numpy as np
import pandas as pd

from config import SCREEN_WIDTH, SCREEN_HEIGHT
from src.categories import add_category_column


def preprocess_gaze_data(df: pd.DataFrame) -> pd.DataFrame:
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
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.copy()
    df = df.sort_values(["TRIAL_INDEX", "TIMESTAMP"]).reset_index(drop=True)

    left_valid = df["LEFT_GAZE_X"].between(0, SCREEN_WIDTH) & df["LEFT_GAZE_Y"].between(0, SCREEN_HEIGHT)
    right_valid = df["RIGHT_GAZE_X"].between(0, SCREEN_WIDTH) & df["RIGHT_GAZE_Y"].between(0, SCREEN_HEIGHT)

    df["LEFT_VALID"] = left_valid
    df["RIGHT_VALID"] = right_valid

    df["GAZE_X"] = np.nan
    df["GAZE_Y"] = np.nan

    both_valid = left_valid & right_valid
    only_left_valid = left_valid & ~right_valid
    only_right_valid = right_valid & ~left_valid

    df.loc[both_valid, "GAZE_X"] = (df.loc[both_valid, "LEFT_GAZE_X"] + df.loc[both_valid, "RIGHT_GAZE_X"]) / 2
    df.loc[both_valid, "GAZE_Y"] = (df.loc[both_valid, "LEFT_GAZE_Y"] + df.loc[both_valid, "RIGHT_GAZE_Y"]) / 2

    df.loc[only_left_valid, "GAZE_X"] = df.loc[only_left_valid, "LEFT_GAZE_X"]
    df.loc[only_left_valid, "GAZE_Y"] = df.loc[only_left_valid, "LEFT_GAZE_Y"]

    df.loc[only_right_valid, "GAZE_X"] = df.loc[only_right_valid, "RIGHT_GAZE_X"]
    df.loc[only_right_valid, "GAZE_Y"] = df.loc[only_right_valid, "RIGHT_GAZE_Y"]

    df["VALID_SAMPLE"] = (
        df["GAZE_X"].notna() & df["GAZE_Y"].notna()
        & df["TIMESTAMP"].notna() & df["TRIAL_INDEX"].notna()
    )

    clean_df = df[df["VALID_SAMPLE"]].copy()

    # Retain the original timeline. After removing invalid samples, the
    # detector can identify gaps from consecutive surviving timestamps.
    clean_df["GAP_FROM_PREVIOUS_MS"] = (
        clean_df.groupby("TRIAL_INDEX")["TIMESTAMP"].diff()
    )

    clean_df["TIME_FROM_TRIAL_START"] = (
        clean_df["TIMESTAMP"]
        - clean_df.groupby("TRIAL_INDEX")["TIMESTAMP"].transform("min")
    )

    # Automatically map categories
    clean_df = add_category_column(clean_df)  # <--- ADDED HERE

    return clean_df