from pathlib import Path
import pandas as pd


def load_raw_eyetracking_file(path: Path) -> pd.DataFrame:
    """
    Loads a single raw eye-tracking file.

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