import pandas as pd


def detect_fixations_idt(
    df: pd.DataFrame,
    dispersion_threshold: float = 35.0,
    min_duration_ms: float = 100.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detects fixations using a simple I-DT algorithm.

    Returns:

    1. A dataframe containing detected fixations.
    2. A dataframe containing gaze samples assigned to fixation IDs.
    """

    fixations = []
    assigned_samples = []

    fixation_id = 0

    for trial_index, trial_df in df.groupby("TRIAL_INDEX"):

        trial_df = (
            trial_df
            .sort_values("TIMESTAMP")
            .reset_index(drop=True)
        )

        start = 0

        while start < len(trial_df):

            end = start + 1

            while end < len(trial_df):

                window = trial_df.iloc[start:end + 1]

                x_dispersion = (
                    window["GAZE_X"].max()
                    - window["GAZE_X"].min()
                )

                y_dispersion = (
                    window["GAZE_Y"].max()
                    - window["GAZE_Y"].min()
                )

                total_dispersion = (
                    x_dispersion + y_dispersion
                )

                if total_dispersion > dispersion_threshold:
                    break

                end += 1

            window = trial_df.iloc[start:end]

            if len(window) > 1:

                duration = (
                    window["TIMESTAMP"].iloc[-1]
                    - window["TIMESTAMP"].iloc[0]
                )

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
                        "TrialTextShown": (
                            window["TrialTextShown"].iloc[0]
                            if "TrialTextShown" in window.columns
                            else None
                        ),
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
        samples_with_fixation_df = pd.concat(
            assigned_samples,
            ignore_index=True
        )
    else:
        samples_with_fixation_df = pd.DataFrame()

    return fixations_df, samples_with_fixation_df