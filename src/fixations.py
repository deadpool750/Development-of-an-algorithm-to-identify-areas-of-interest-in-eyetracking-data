"""Fixation detection with I-DT, respecting gaps in gaze recordings."""
import numpy as np
import pandas as pd

FIXATION_COLUMNS = [
    "FIXATION_ID", "TRIAL_INDEX", "START_TIMESTAMP", "END_TIMESTAMP",
    "DURATION_MS", "FIXATION_X", "FIXATION_Y", "N_SAMPLES", "TrialTextShown",
]


def detect_fixations_idt(
    df: pd.DataFrame,
    dispersion_threshold: float = 35.0,
    min_duration_ms: float = 100.0,
    max_sample_gap_ms: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect I-DT fixations without joining samples separated by a long time gap.

    TIMESTAMP and both duration parameters must share the same unit (milliseconds).
    Gap > max_sample_gap_ms ends the candidate sequence even if points are close.
    Gaps equal to the threshold are allowed. A gap within a candidate fixation
    is not bridged or included in a fixation's assigned samples.
    """
    if dispersion_threshold <= 0 or min_duration_ms <= 0 or max_sample_gap_ms <= 0:
        raise ValueError("I-DT parameters must be positive")

    required = {"TRIAL_INDEX", "TIMESTAMP", "GAZE_X", "GAZE_Y"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    fixations = []
    assigned_samples = []
    fixation_id = 0
    output_sample_columns = list(df.columns)
    for col in ("FIXATION_ID", "FIXATION_X", "FIXATION_Y"):
        if col not in output_sample_columns:
            output_sample_columns.append(col)

    # Defensive: ignore rows without usable gaze/time data, even if this function
    # is called without preprocess_gaze_data.
    valid = df.dropna(subset=["TRIAL_INDEX", "TIMESTAMP", "GAZE_X", "GAZE_Y"])
    for trial_index, trial_df in valid.groupby("TRIAL_INDEX", sort=True):
        trial_df = trial_df.sort_values("TIMESTAMP", kind="stable").reset_index(drop=True)
        timestamps = trial_df["TIMESTAMP"].to_numpy(dtype=float)
        xs = trial_df["GAZE_X"].to_numpy(dtype=float)
        ys = trial_df["GAZE_Y"].to_numpy(dtype=float)

        # Split BEFORE applying I-DT: no candidate window crosses an invalid gap.
        gap_boundaries = np.flatnonzero(
            (np.diff(timestamps) > max_sample_gap_ms)
            | (np.diff(timestamps) <= 0)
        ) + 1
        boundaries = np.r_[0, gap_boundaries, len(trial_df)]

        for segment_start, segment_end in zip(boundaries[:-1], boundaries[1:]):
            start = int(segment_start)
            end_limit = int(segment_end)
            while start < end_limit - 1:
                end = start + 1
                x_min = x_max = xs[start]
                y_min = y_max = ys[start]

                # Incremental extrema preserve original I-DT dispersion definition,
                # while avoiding repeated DataFrame window scans.
                while end < end_limit:
                    x_min = min(x_min, xs[end])
                    x_max = max(x_max, xs[end])
                    y_min = min(y_min, ys[end])
                    y_max = max(y_max, ys[end])
                    if x_max - x_min + y_max - y_min > dispersion_threshold:
                        break
                    end += 1

                # Candidate is [start, end); first out-of-threshold point excluded.
                duration = timestamps[end - 1] - timestamps[start]
                if duration >= min_duration_ms:
                    fixation_id += 1
                    window = trial_df.iloc[start:end].copy()
                    fixation_x = float(xs[start:end].mean())
                    fixation_y = float(ys[start:end].mean())
                    fixations.append({
                        "FIXATION_ID": fixation_id,
                        "TRIAL_INDEX": trial_index,
                        "START_TIMESTAMP": timestamps[start],
                        "END_TIMESTAMP": timestamps[end - 1],
                        "DURATION_MS": duration,
                        "FIXATION_X": fixation_x,
                        "FIXATION_Y": fixation_y,
                        "N_SAMPLES": end - start,
                        "TrialTextShown": (window["TrialTextShown"].iloc[0]
                                           if "TrialTextShown" in window else None),
                    })
                    window["FIXATION_ID"] = fixation_id
                    window["FIXATION_X"] = fixation_x
                    window["FIXATION_Y"] = fixation_y
                    assigned_samples.append(window)
                    start = end
                else:
                    start += 1

    return (
        pd.DataFrame(fixations, columns=FIXATION_COLUMNS),
        pd.concat(assigned_samples, ignore_index=True)
        if assigned_samples else pd.DataFrame(columns=output_sample_columns),
    )
