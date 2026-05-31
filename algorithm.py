import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots


SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1200
SCREEN_DIAGONAL = np.sqrt(SCREEN_WIDTH ** 2 + SCREEN_HEIGHT ** 2)

INPUT_FILE = Path("data/01.txt")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_raw_eyetracking_file(path: Path) -> pd.DataFrame:
    """
    Loads a single raw eyetracking file.
    The file is comma-separated and uses "." for missing values.
    """

    df = pd.read_csv(
        path,
        sep=",",
        na_values=[".", "NA", "NaN", ""]
    )

    df.columns = df.columns.str.strip()

    print("Loaded columns:")
    print(df.columns.tolist())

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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detects fixations using a simple I-DT algorithm.

    The function returns:
    - a dataframe with detected fixations,
    - a dataframe with gaze samples assigned to fixation IDs.
    """

    fixations = []
    assigned_samples = []

    fixation_id = 0

    for trial_index, trial_df in df.groupby("TRIAL_INDEX"):
        trial_df = trial_df.sort_values("TIMESTAMP").reset_index(drop=True)

        start = 0

        while start < len(trial_df):
            end = start + 1

            while end < len(trial_df):
                window = trial_df.iloc[start:end + 1]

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

                    fixation_x = window["GAZE_X"].mean()
                    fixation_y = window["GAZE_Y"].mean()

                    fixations.append({
                        "FIXATION_ID": fixation_id,
                        "TRIAL_INDEX": trial_index,
                        "START_TIMESTAMP": window["TIMESTAMP"].iloc[0],
                        "END_TIMESTAMP": window["TIMESTAMP"].iloc[-1],
                        "DURATION_MS": duration,
                        "FIXATION_X": fixation_x,
                        "FIXATION_Y": fixation_y,
                        "N_SAMPLES": len(window),
                        "TrialTextShown": window["TrialTextShown"].iloc[0]
                        if "TrialTextShown" in window.columns else None,
                    })

                    window_with_id = window.copy()
                    window_with_id["FIXATION_ID"] = fixation_id
                    window_with_id["FIXATION_X"] = fixation_x
                    window_with_id["FIXATION_Y"] = fixation_y

                    assigned_samples.append(window_with_id)

                    start = end
                else:
                    start += 1
            else:
                start += 1

    fixations_df = pd.DataFrame(fixations)

    if assigned_samples:
        samples_with_fixation_df = pd.concat(assigned_samples, ignore_index=True)
    else:
        samples_with_fixation_df = pd.DataFrame()

    return fixations_df, samples_with_fixation_df

def calculate_fixation_error(samples_with_fixation_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculates the distance between each gaze sample and the center of its fixation.

    The percentage error is calculated relative to the screen diagonal.
    """

    df = samples_with_fixation_df.copy()

    df["DISTANCE_TO_FIXATION_PX"] = np.sqrt(
        (df["GAZE_X"] - df["FIXATION_X"]) ** 2
        + (df["GAZE_Y"] - df["FIXATION_Y"]) ** 2
    )

    df["PERCENTAGE_ERROR"] = (
        df["DISTANCE_TO_FIXATION_PX"] / SCREEN_DIAGONAL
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


def print_preprocessing_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame, fixations_df: pd.DataFrame) -> None:
    """
    Prints a simple report to check whether preprocessing worked correctly.
    """

    total_samples = len(raw_df)
    valid_samples = len(clean_df)
    invalid_samples = total_samples - valid_samples

    print("Preprocessing data report")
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

def print_error_report(samples_error_df: pd.DataFrame, fixation_error_df: pd.DataFrame) -> None:
    """
    Prints error statistics for distances between gaze samples and fixation centers.
    """

    print()
    print("Fixation error report")
    print(f"Screen diagonal: {SCREEN_DIAGONAL:.2f} px")
    print()

    print("Sample-level distance statistics:")
    print(samples_error_df["DISTANCE_TO_FIXATION_PX"].describe())

    print()
    print("Sample-level percentage error statistics:")
    print(samples_error_df["PERCENTAGE_ERROR"].describe())

    print()
    print("Fixation-level mean distance statistics:")
    print(fixation_error_df["MEAN_DISTANCE_PX"].describe())

    print()
    print("Fixation-level mean percentage error statistics:")
    print(fixation_error_df["MEAN_PERCENTAGE_ERROR"].describe())


def plot_trial(
    clean_df: pd.DataFrame,
    fixations_df: pd.DataFrame,
    samples_error_df: pd.DataFrame,
    fixation_error_df: pd.DataFrame,
    trial_index: int
) -> None:
    """
    Creates an interactive Plotly HTML plot with gaze samples and detected fixations.
    Error statistics are displayed in a table on the right side of the plot.
    """

    trial_samples = clean_df[clean_df["TRIAL_INDEX"] == trial_index]
    trial_fixations = fixations_df[fixations_df["TRIAL_INDEX"] == trial_index]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.68, 0.32],
        specs=[[{"type": "scatter"}, {"type": "table"}]],
        subplot_titles=(
            f"Gaze samples and detected fixations for trial {trial_index}",
            "Fixation error statistics"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=trial_samples["GAZE_X"],
            y=trial_samples["GAZE_Y"],
            mode="markers",
            name="Gaze samples",
            marker=dict(
                size=4,
                opacity=0.35
            ),
            text=trial_samples["TIMESTAMP"],
            hovertemplate=(
                "Gaze sample<br>"
                "X: %{x:.2f}<br>"
                "Y: %{y:.2f}<br>"
                "Timestamp: %{text}<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    if not trial_fixations.empty:
        fig.add_trace(
            go.Scatter(
                x=trial_fixations["FIXATION_X"],
                y=trial_fixations["FIXATION_Y"],
                mode="markers",
                name="Detected fixations",
                marker=dict(
                    size=12,
                    symbol="x"
                ),
                text=trial_fixations["DURATION_MS"],
                hovertemplate=(
                    "Fixation<br>"
                    "X: %{x:.2f}<br>"
                    "Y: %{y:.2f}<br>"
                    "Duration: %{text} ms<extra></extra>"
                )
            ),
            row=1,
            col=1
        )

    stats_rows = [
        ["Sample-level distance", ""],
        ["Count", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].count():.0f}"],
        ["Mean", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].mean():.3f} px"],
        ["Std", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].std():.3f} px"],
        ["Min", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].min():.3f} px"],
        ["25%", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].quantile(0.25):.3f} px"],
        ["50%", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].quantile(0.50):.3f} px"],
        ["75%", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].quantile(0.75):.3f} px"],
        ["Max", f"{samples_error_df['DISTANCE_TO_FIXATION_PX'].max():.3f} px"],

        ["", ""],
        ["Sample-level percentage error", ""],
        ["Mean", f"{samples_error_df['PERCENTAGE_ERROR'].mean():.3f}%"],
        ["Max", f"{samples_error_df['PERCENTAGE_ERROR'].max():.3f}%"],

        ["", ""],
        ["Fixation-level mean distance", ""],
        ["Count", f"{fixation_error_df['MEAN_DISTANCE_PX'].count():.0f}"],
        ["Mean", f"{fixation_error_df['MEAN_DISTANCE_PX'].mean():.3f} px"],
        ["Std", f"{fixation_error_df['MEAN_DISTANCE_PX'].std():.3f} px"],
        ["Min", f"{fixation_error_df['MEAN_DISTANCE_PX'].min():.3f} px"],
        ["25%", f"{fixation_error_df['MEAN_DISTANCE_PX'].quantile(0.25):.3f} px"],
        ["50%", f"{fixation_error_df['MEAN_DISTANCE_PX'].quantile(0.50):.3f} px"],
        ["75%", f"{fixation_error_df['MEAN_DISTANCE_PX'].quantile(0.75):.3f} px"],
        ["Max", f"{fixation_error_df['MEAN_DISTANCE_PX'].max():.3f} px"],

        ["", ""],
        ["Fixation-level percentage error", ""],
        ["Mean", f"{fixation_error_df['MEAN_PERCENTAGE_ERROR'].mean():.3f}%"],
        ["Max", f"{fixation_error_df['MEAN_PERCENTAGE_ERROR'].max():.3f}%"],
    ]

    fig.add_trace(
        go.Table(
            header=dict(
                values=["Metric", "Value"],
                align="left"
            ),
            cells=dict(
                values=[
                    [row[0] for row in stats_rows],
                    [row[1] for row in stats_rows]
                ],
                align="left",
                height=24
            )
        ),
        row=1,
        col=2
    )

    fig.update_xaxes(
        title_text="X coordinate [px]",
        range=[0, SCREEN_WIDTH],
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Y coordinate [px]",
        range=[SCREEN_HEIGHT, 0],
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1
    )

    fig.update_layout(
        width=1500,
        height=800,
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
        title_text="Interactive fixation detection preview with error statistics"
    )

    output_path = OUTPUT_DIR / f"trial_{trial_index}_fixations_with_stats.html"

    fig.write_html(output_path)
    fig.show()

    print(f"Interactive plot with statistics saved to: {output_path}")


def main():
    raw_df = load_raw_eyetracking_file(INPUT_FILE)

    clean_df = preprocess_gaze_data(raw_df)

    fixations_df, samples_with_fixation_df = detect_fixations_idt(
        clean_df,
        dispersion_threshold=35.0,
        min_duration_ms=100.0
    )

    samples_error_df, fixation_error_df = calculate_fixation_error(samples_with_fixation_df)

    clean_df.to_csv(OUTPUT_DIR / "01_clean_samples.csv", index=False)
    fixations_df.to_csv(OUTPUT_DIR / "01_fixations.csv", index=False)
    samples_error_df.to_csv(OUTPUT_DIR / "01_samples_with_fixation_error.csv", index=False)
    fixation_error_df.to_csv(OUTPUT_DIR / "01_fixation_error_summary.csv", index=False)

    print_preprocessing_report(raw_df, clean_df, fixations_df)
    print_error_report(samples_error_df, fixation_error_df)

    first_trial = clean_df["TRIAL_INDEX"].min()
    plot_trial(clean_df, fixations_df, samples_error_df, fixation_error_df, first_trial)


if __name__ == "__main__":
    main()