"""Synthetic regression tests for independent spatial AOI detection."""

import numpy as np
import pandas as pd
import pytest

from src.aoi_detection import detect_aois_dbscan


def points(trial=1, participant=None):
    # Two tight, well-separated groups plus one isolated point.
    coords = [(100, 100), (102, 100), (99, 102), (103, 101),
              (200, 100), (202, 99), (201, 102), (198, 100),
              (350, 280)]
    df = pd.DataFrame({
        "TRIAL_INDEX": trial,
        "FIXATION_ID": range(1, len(coords) + 1),
        "FIXATION_X": [x for x, _ in coords],
        "FIXATION_Y": [y for _, y in coords],
        "DURATION_MS": [150.] * len(coords),
        "START_TIMESTAMP": np.arange(len(coords)) * 200.,
        "END_TIMESTAMP": np.arange(len(coords)) * 200. + 150.,
        "TrialTextShown": "test",
    })
    if participant is not None:
        df["PARTICIPANT_ID"] = participant
    return df


def test_two_clusters_plus_noise_and_summary():
    df = points()
    untouched = df.copy(deep=True)
    labelled, summary = detect_aois_dbscan(df, eps_px=12, min_samples=3)
    pd.testing.assert_frame_equal(df, untouched)
    assert labelled["AOI_ID"].tolist() == [0] * 4 + [1] * 4 + [-1]
    assert labelled["AOI_STATUS"].tolist() == ["cluster"] * 8 + ["noise"]
    assert summary["N_FIXATIONS"].tolist() == [4, 4]
    assert summary["TOTAL_FIXATION_DURATION_MS"].tolist() == [600, 600]
    assert summary["AOI_CENTER_X"].iloc[0] < summary["AOI_CENTER_X"].iloc[1]
    assert "START_TIMESTAMP" in labelled.columns


def test_independent_trials_and_participants():
    a = points(trial=1, participant="01")
    b = points(trial=2, participant="01").assign(FIXATION_ID=lambda f: f.FIXATION_ID + 100)
    c = points(trial=1, participant="02").assign(FIXATION_ID=lambda f: f.FIXATION_ID + 200)
    result, summary = detect_aois_dbscan(pd.concat([a, b, c], ignore_index=True), eps_px=12)
    for _, g in result.groupby(["PARTICIPANT_ID", "TRIAL_INDEX"]):
        assert sorted(g.AOI_ID.unique().tolist()) == [-1, 0, 1]
    assert len(summary) == 6
    assert result.loc[0, "AOI_ID"] == 0
    assert result.loc[9, "AOI_ID"] == 0
    assert result.loc[18, "AOI_ID"] == 0


def test_too_few_points_are_noise():
    df = points().head(2)
    labelled, summary = detect_aois_dbscan(df, eps_px=100, min_samples=3)
    assert labelled.AOI_ID.tolist() == [-1, -1]
    assert summary.empty


def test_nonfinite_coords_and_missing_trial_are_invalid_not_dropped():
    df = points()
    df[["FIXATION_X", "FIXATION_Y"]] = df[["FIXATION_X", "FIXATION_Y"]].astype(float)
    df.loc[0, "FIXATION_X"] = np.nan
    df.loc[1, "FIXATION_Y"] = float("inf")
    df.loc[2, "TRIAL_INDEX"] = np.nan
    result, summary = detect_aois_dbscan(df, eps_px=12, min_samples=3)
    assert len(result) == len(df)
    assert result.loc[:2, "AOI_STATUS"].tolist() == ["invalid"] * 3
    assert (result.loc[:2, "AOI_ID"] == -1).all()
    assert (summary.N_FIXATIONS > 0).all()


def test_cluster_numbers_sorted_left_to_right_even_if_rows_shuffled():
    df = points().sample(frac=1, random_state=42)
    labelled, summary = detect_aois_dbscan(df, eps_px=12, min_samples=3)
    assert summary.AOI_ID.tolist() == [0, 1]
    assert labelled.loc[labelled.FIXATION_X < 150, "AOI_ID"].eq(0).all()
    assert labelled.loc[labelled.FIXATION_X.between(190, 210), "AOI_ID"].eq(1).all()


def test_duration_optional_nan_not_zero():
    df = points().drop(columns=["DURATION_MS"])
    _, summary = detect_aois_dbscan(df, eps_px=12)
    assert summary.TOTAL_FIXATION_DURATION_MS.isna().all()


def test_empty_frame():
    labelled, summary = detect_aois_dbscan(points().head(0))
    assert labelled.empty and summary.empty
    assert {"AOI_ID", "AOI_STATUS"}.issubset(labelled.columns)
    assert "AOI_CENTER_X" in summary.columns


@pytest.mark.parametrize("bad_eps", [0, -1, np.nan, np.inf, "bad"])
def test_eps_validation(bad_eps):
    with pytest.raises(ValueError, match="eps_px"):
        detect_aois_dbscan(points(), eps_px=bad_eps)


@pytest.mark.parametrize("bad_n", [0, -1, 1.5, True])
def test_min_samples_validation(bad_n):
    with pytest.raises(ValueError, match="min_samples"):
        detect_aois_dbscan(points(), min_samples=bad_n)


def test_missing_columns():
    with pytest.raises(ValueError, match="FIXATION_Y"):
        detect_aois_dbscan(points().drop(columns="FIXATION_Y"))


def test_prevent_per_sample_rows():
    df = points()
    df.loc[1, "FIXATION_ID"] = df.loc[0, "FIXATION_ID"]
    with pytest.raises(ValueError, match="one row per fixation"):
        detect_aois_dbscan(df)


def test_connected_density_merges_adjacent_spots():
    # Illustrates DBSCAN's known chaining property; not one AOI per glyph.
    df = pd.DataFrame({"TRIAL_INDEX": [1] * 7,
                       "FIXATION_X": [0, 10, 20, 30, 40, 50, 60],
                       "FIXATION_Y": [100] * 7})
    labelled, summary = detect_aois_dbscan(df, eps_px=11, min_samples=3)
    assert labelled.AOI_ID.eq(0).all()
    assert len(summary) == 1


def test_duplicate_external_dataframe_index_is_safe():
    df = points()
    df.index = [0] * len(df)
    labelled, _ = detect_aois_dbscan(df, eps_px=12)
    assert labelled.AOI_ID.tolist() == [0] * 4 + [1] * 4 + [-1]
