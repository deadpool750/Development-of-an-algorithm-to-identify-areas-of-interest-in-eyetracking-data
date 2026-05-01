import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1200

INPUT_FILE = Path("data/01.txt")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_raw_eyetracking_file(path: Path) -> pd.DataFrame:
    """
    Loads a single raw eyetracking file.
    The dataset is expected to contain columns such as:
    TIMESTAMP, TRIAL_INDEX, LEFT_GAZE_X, LEFT_GAZE_Y, RIGHT_GAZE_X, RIGHT_GAZE_Y, TrialTextShown.
    """

    df = pd.read_csv(
        path,
        sep="\t",
        na_values=[".", "NA", "NaN", ""],
        engine="python"
    )

    df.columns = df.columns.str.strip()

    return df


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
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.sort_values(["TRIAL_INDEX", "TIMESTAMP"]).reset_index(drop=True)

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

    df.loc[both_valid, "GAZE_X"] = (
        df.loc[both_valid, "LEFT_GAZE_X"] + df.loc[both_valid, "RIGHT_GAZE_X"]
    ) / 2

    df.loc[both_valid, "GAZE_Y"] = (
        df.loc[both_valid, "LEFT_GAZE_Y"] + df.loc[both_valid, "RIGHT_GAZE_Y"]
    ) / 2

    df.loc[only_left_valid, "GAZE_X"] = df.loc[only_left_valid, "LEFT_GAZE_X"]
    df.loc[only_left_valid, "GAZE_Y"] = df.loc[only_left_valid, "LEFT_GAZE_Y"]

    df.loc[only_right_valid, "GAZE_X"] = df.loc[only_right_valid, "RIGHT_GAZE_X"]
    df.loc[only_right_valid, "GAZE_Y"] = df.loc[only_right_valid, "RIGHT_GAZE_Y"]

    df["VALID_SAMPLE"] = df["GAZE_X"].notna() & df["GAZE_Y"].notna()

    clean_df = df[df["VALID_SAMPLE"]].copy()

    clean_df["TIME_FROM_TRIAL_START"] = (
        clean_df["TIMESTAMP"]
        - clean_df.groupby("TRIAL_INDEX")["TIMESTAMP"].transform("min")
    )

    return clean_df


def detect_fixations_idt(
    df: pd.DataFrame,
    dispersion_threshold: float = 35.0,
    min_duration_ms: float = 100.0
) -> pd.DataFrame:
    """
    Detects fixations using a simple I-DT algorithm.

    I-DT means Identification by Dispersion Threshold.
    The idea is simple:
    if gaze points stay within a small spatial area for long enough,
    they are treated as one fixation.
    """

    fixations = []

    fixation_id = 0

    for trial_index, trial_df in df.groupby("TRIAL_INDEX"):
        trial_df = trial_df.sort_values("TIMESTAMP").reset_index(drop=True)

        start = 0

        while start < len(trial_df):
            end = start + 1

            while end < len(trial_df):
                window = trial_df.iloc[start:end + 1]

                duration = window["TIMESTAMP"].iloc[-1] - window["TIMESTAMP"].iloc[0]

                x_dispersion = window["GAZE_X"].max() - window["GAZE_X"].min()
                y_dispersion = window["GAZE_Y"].max() - window["GAZE_Y"].min()
                total_dispersion = x_dispersion + y_dispersion

                if total_dispersion > dispersion_threshold:
                    break

                end += 1

            window = trial_df.iloc[start:end]

            if len(window) > 1:
                duration = window["TIMESTAMP"].iloc[-1] - window["TIMESTAMP"].iloc[0]

                if duration >= min_duration_ms:
                    fixation_id += 1

                    fixations.append({
                        "FIXATION_ID": fixation_id,
                        "TRIAL_INDEX": trial_index,
                        "START_TIMESTAMP": window["TIMESTAMP"].iloc[0],
                        "END_TIMESTAMP": window["TIMESTAMP"].iloc[-1],
                        "DURATION_MS": duration,
                        "FIXATION_X": window["GAZE_X"].mean(),
                        "FIXATION_Y": window["GAZE_Y"].mean(),
                        "N_SAMPLES": len(window),
                        "TrialTextShown": window["TrialTextShown"].iloc[0]
                        if "TrialTextShown" in window.columns else None,
                    })

                    start = end
                else:
                    start += 1
            else:
                start += 1

    return pd.DataFrame(fixations)


def print_preprocessing_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame, fixations_df: pd.DataFrame) -> None:
    """
    Prints a simple report to check whether preprocessing worked correctly.
    """

    total_samples = len(raw_df)
    valid_samples = len(clean_df)
    invalid_samples = total_samples - valid_samples

    print("=== PREPROCESSING REPORT ===")
    print(f"Total raw samples:       {total_samples}")
    print(f"Valid samples:           {valid_samples}")
    print(f"Invalid samples removed: {invalid_samples}")
    print(f"Valid sample percentage: {valid_samples / total_samples * 100:.2f}%")
    print()
    print(f"Number of trials:        {clean_df['TRIAL_INDEX'].nunique()}")
    print(f"Number of fixations:     {len(fixations_df)}")

    if not fixations_df.empty:
        print()
        print("Fixation duration statistics:")
        print(fixations_df["DURATION_MS"].describe())


def plot_trial(clean_df: pd.DataFrame, fixations_df: pd.DataFrame, trial_index: int) -> None:
    """
    Plots gaze samples and detected fixations for one selected trial.
    """

    trial_samples = clean_df[clean_df["TRIAL_INDEX"] == trial_index]
    trial_fixations = fixations_df[fixations_df["TRIAL_INDEX"] == trial_index]

    plt.figure(figsize=(10, 6))

    plt.scatter(
        trial_samples["GAZE_X"],
        trial_samples["GAZE_Y"],
        s=5,
        alpha=0.3,
        label="Gaze samples"
    )

    if not trial_fixations.empty:
        plt.scatter(
            trial_fixations["FIXATION_X"],
            trial_fixations["FIXATION_Y"],
            s=80,
            marker="x",
            label="Detected fixations"
        )

    plt.gca().invert_yaxis()
    plt.xlim(0, SCREEN_WIDTH)
    plt.ylim(SCREEN_HEIGHT, 0)
    plt.xlabel("X coordinate [px]")
    plt.ylabel("Y coordinate [px]")
    plt.title(f"Gaze samples and detected fixations for trial {trial_index}")
    plt.legend()
    plt.grid(True)

    output_path = OUTPUT_DIR / f"trial_{trial_index}_fixations.png"
    plt.savefig(output_path, dpi=150)
    plt.show()

    print(f"Plot saved to: {output_path}")


def main():
    raw_df = load_raw_eyetracking_file(INPUT_FILE)

    clean_df = preprocess_gaze_data(raw_df)

    fixations_df = detect_fixations_idt(
        clean_df,
        dispersion_threshold=35.0,
        min_duration_ms=100.0
    )

    clean_df.to_csv(OUTPUT_DIR / "01_clean_samples.csv", index=False)
    fixations_df.to_csv(OUTPUT_DIR / "01_fixations.csv", index=False)

    print_preprocessing_report(raw_df, clean_df, fixations_df)

    first_trial = clean_df["TRIAL_INDEX"].min()
    plot_trial(clean_df, fixations_df, first_trial)


if __name__ == "__main__":
    main()