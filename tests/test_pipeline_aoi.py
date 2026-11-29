"""Regression and contract tests for the existing I-DT -> AOI pipeline.

Run from repository root:
    python -m unittest discover -s tests -p "test_*.py" -v

Tests are intentionally independent of private/raw participant data.
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import main as cli
from src.loader import load_raw_eyetracking_file
from src.preprocessing import preprocess_gaze_data
from src.fixations import detect_fixations_idt
from src.aoi.dbscan import detect_aois_dbscan
from src.aoi.agglomerative import detect_aois_agglomerative
from src.aoi.gmm import detect_aois_gmm
from src.aoi.runner import run_aoi_detection, resolve_aoi_parameters, AVAILABLE_AOI_METHODS
from src.pipeline import save_participant_aoi, process_aoi_from_saved_fixations


METHODS = {
    "dbscan": (detect_aois_dbscan, {"eps_px": 20, "min_samples": 2}),
    "agglomerative": (detect_aois_agglomerative,
                      {"distance_threshold_px": 40, "linkage": "average", "min_cluster_size": 2}),
    "gmm": (detect_aois_gmm,
            {"max_components": 3, "covariance_type": "diag", "min_cluster_size": 2,
             "random_state": 42, "n_init": 1}),
}


def fixture_fixations(trials=(1,)):
    rows = []
    fid = 0
    for trial in trials:
        for x, y in [(100, 100), (101, 102), (103, 99), (105, 101),
                     (350, 110), (352, 108), (354, 112), (356, 109)]:
            fid += 1
            rows.append({"PARTICIPANT_ID": "01", "TRIAL_INDEX": trial, "FIXATION_ID": fid,
                         "FIXATION_X": float(x), "FIXATION_Y": float(y),
                         "DURATION_MS": 160., "TrialTextShown": "unir"})
    return pd.DataFrame(rows)


def write_raw_trial(path):
    # Four time-separated I-DT fixations, two per spatial AOI.
    records = []
    for k, x in enumerate((100., 102., 400., 402.)):
        for delta in range(0, 130, 10):
            records.append({
                "TRIAL_INDEX": 1, "TIMESTAMP": k * 300 + delta,
                "LEFT_GAZE_X": x, "LEFT_GAZE_Y": 120.,
                "RIGHT_GAZE_X": x, "RIGHT_GAZE_Y": 120.,
                "TrialTextShown": "unir",
            })
    pd.DataFrame(records).to_csv(path, index=False)


class TestInputAndIDT(unittest.TestCase):
    def test_loader_strips_columns_and_recognizes_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "01.txt"
            path.write_text(" TIMESTAMP , LEFT_GAZE_X\n0,100\n10,.\n", encoding="utf-8")
            df = load_raw_eyetracking_file(path)
            self.assertEqual(list(df.columns), ["TIMESTAMP", "LEFT_GAZE_X"])
            self.assertTrue(pd.isna(df.loc[1, "LEFT_GAZE_X"]))

    def test_preprocessing_binocular_and_monocular_fallback(self):
        raw = pd.DataFrame({
            "TRIAL_INDEX": [1, 1, 1, 2], "TIMESTAMP": [0, 10, 20, 0],
            "LEFT_GAZE_X": [100, 100, -1, -1],
            "LEFT_GAZE_Y": [100, 105, -1, -1],
            "RIGHT_GAZE_X": [120, -1, 130, -1],
            "RIGHT_GAZE_Y": [110, -1, 135, -1],
            "TrialTextShown": ["unir", "unir", "unir", "unir"],
        })
        copy = raw.copy(deep=True)
        clean = preprocess_gaze_data(raw)
        self.assertEqual(len(clean), 3)
        self.assertEqual(clean["GAZE_X"].tolist(), [110., 100., 130.])
        self.assertEqual(clean["GAZE_Y"].tolist(), [105., 105., 135.])
        self.assertEqual(clean["CATEGORY"].unique().tolist(), ["Short - Words"])
        assert_frame_equal(raw, copy)

    def test_idt_detects_fixed_gaze(self):
        df = pd.DataFrame({"TRIAL_INDEX": [1]*13, "TIMESTAMP": np.arange(0, 130, 10),
                           "GAZE_X": [500.]*13, "GAZE_Y": [600.]*13,
                           "TrialTextShown": ["unir"]*13})
        fix, samples = detect_fixations_idt(df)
        self.assertEqual(len(fix), 1)
        self.assertEqual(len(samples), 13)
        self.assertEqual(fix.loc[0, "DURATION_MS"], 120.)
        self.assertEqual(fix.loc[0, "FIXATION_X"], 500.)

    def test_idt_does_not_bridge_large_gap(self):
        times = list(range(0, 130, 10)) + list(range(400, 530, 10))
        df = pd.DataFrame({"TRIAL_INDEX": [1]*len(times), "TIMESTAMP": times,
                           "GAZE_X": [500.]*len(times), "GAZE_Y": [600.]*len(times)})
        fix, samples = detect_fixations_idt(df)
        self.assertEqual(len(fix), 2)
        self.assertEqual(fix["START_TIMESTAMP"].tolist(), [0., 400.])
        self.assertEqual(len(samples), 26)

    def test_idt_very_short_or_empty(self):
        short = pd.DataFrame({"TRIAL_INDEX": [1, 1], "TIMESTAMP": [0, 10],
                              "GAZE_X": [100, 100], "GAZE_Y": [100, 100]})
        fix, sample = detect_fixations_idt(short)
        self.assertTrue(fix.empty)
        self.assertTrue(sample.empty)

    def test_idt_invalid_parameters(self):
        empty = pd.DataFrame(columns=["TRIAL_INDEX", "TIMESTAMP", "GAZE_X", "GAZE_Y"])
        with self.assertRaises(ValueError):
            detect_fixations_idt(empty, min_duration_ms=0)


class TestAOIContracts(unittest.TestCase):
    def test_methods_registered(self):
        self.assertEqual(set(AVAILABLE_AOI_METHODS), set(METHODS))

    def test_two_separated_clouds_and_consistent_schema(self):
        df = fixture_fixations()
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                before = df.copy(deep=True)
                labels, summary = func(df, **params)
                assert_frame_equal(df, before)
                self.assertEqual(len(labels), len(df))
                self.assertEqual(len(summary), 2)
                self.assertEqual(set(labels["AOI_STATUS"]), {"cluster"})
                self.assertEqual(set(labels["AOI_ID"]), {0, 1})
                self.assertEqual(summary["N_FIXATIONS"].sum(), len(df))
                self.assertLess(summary.iloc[0]["AOI_CENTER_X"], summary.iloc[1]["AOI_CENTER_X"])
                self.assertTrue({"PARTICIPANT_ID", "TRIAL_INDEX", "AOI_ID", "AOI_CENTER_X",
                                 "AOI_CENTER_Y", "TOTAL_FIXATION_DURATION_MS"}.issubset(summary.columns))

    def test_independence_of_trial_labels(self):
        df = fixture_fixations(trials=(1, 2))
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                labels, summary = func(df, **params)
                self.assertEqual(len(summary), 4)
                self.assertEqual(summary.groupby("TRIAL_INDEX").size().to_dict(), {1: 2, 2: 2})
                self.assertEqual(labels.groupby("TRIAL_INDEX")["AOI_ID"].nunique().to_dict(), {1: 2, 2: 2})

    def test_invalid_coordinate_is_not_cluster(self):
        df = fixture_fixations()
        df.loc[0, "FIXATION_X"] = np.nan
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                labels, summary = func(df, **params)
                self.assertEqual(labels.loc[0, "AOI_STATUS"], "invalid")
                self.assertEqual(labels.loc[0, "AOI_ID"], -1)
                self.assertEqual(len(labels), len(df))

    def test_no_fit_on_single_fixation(self):
        one = fixture_fixations().iloc[:1].copy()
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                labels, summary = func(one, **params)
                self.assertTrue(summary.empty)
                self.assertEqual(labels.loc[0, "AOI_STATUS"], "noise")
                self.assertEqual(labels.loc[0, "AOI_ID"], -1)

    def test_empty_input_keeps_columns(self):
        empty = fixture_fixations().iloc[:0]
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                labels, summary = func(empty, **params)
                self.assertTrue(labels.empty)
                self.assertTrue(summary.empty)
                self.assertTrue({"AOI_ID", "AOI_STATUS"}.issubset(labels.columns))
                self.assertTrue({"AOI_ID", "AOI_CENTER_X"}.issubset(summary.columns))

    def test_duplicate_fixation_id_is_rejected(self):
        df = fixture_fixations()
        df.loc[1, "FIXATION_ID"] = df.loc[0, "FIXATION_ID"]
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    func(df, **params)

    def test_missing_input_columns_rejected(self):
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    func(pd.DataFrame({"TRIAL_INDEX": [1]}), **params)

    def test_dbscan_noise_outlier(self):
        df = fixture_fixations()
        extra = df.iloc[:1].copy()
        extra["FIXATION_ID"] = 100
        extra["FIXATION_X"] = 1200.
        extra["FIXATION_Y"] = 800.
        data = pd.concat([df, extra], ignore_index=True)
        labels, summary = detect_aois_dbscan(data, eps_px=20, min_samples=2)
        self.assertEqual(len(summary), 2)
        self.assertEqual(labels.iloc[-1]["AOI_STATUS"], "noise")

    def test_gmm_probability_and_bic(self):
        labels, summary = detect_aois_gmm(fixture_fixations(), max_components=3, n_init=1)
        self.assertTrue(labels["GMM_N_COMPONENTS"].notna().all())
        self.assertTrue(labels["GMM_BIC"].map(np.isfinite).all())
        conf = labels["GMM_CONFIDENCE"].to_numpy(dtype=float)
        self.assertTrue(np.logical_and(conf >= 0, conf <= 1).all())

    def test_gmm_reproducible(self):
        df = fixture_fixations()
        a, _ = detect_aois_gmm(df, max_components=3, n_init=1, random_state=42)
        b, _ = detect_aois_gmm(df, max_components=3, n_init=1, random_state=42)
        self.assertEqual(a["AOI_ID"].tolist(), b["AOI_ID"].tolist())

    def test_runner_dispatch_and_invalid_params(self):
        df = fixture_fixations()
        for method, (func, params) in METHODS.items():
            with self.subTest(method=method):
                labels, summary = run_aoi_detection(df, method=method, **params)
                self.assertEqual(len(labels), len(df))
                self.assertGreaterEqual(len(summary), 1)
        with self.assertRaises(ValueError):
            resolve_aoi_parameters("not_a_method")
        with self.assertRaises(ValueError):
            resolve_aoi_parameters("dbscan", {"unknown_setting": 1})
        with self.assertRaises(ValueError):
            detect_aois_agglomerative(df, distance_threshold_px=-1)
        with self.assertRaises(ValueError):
            detect_aois_gmm(df, max_components=0)


class TestPipelineOutputs(unittest.TestCase):
    def test_raw_to_idt_to_dbscan_end_to_end(self):
        import src.pipeline as pipeline
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw_path = root / "01.txt"
            write_raw_trial(raw_path)
            (root / "results").mkdir()
            with patch.object(pipeline, "OUTPUT_DIR", root / "results"):
                with patch("builtins.print"):
                    summary, categories, fix_stats = pipeline.process_single_file(
                        raw_path, aoi_method="dbscan", aoi_parameters={"eps_px":20., "min_samples":2}
                    )
            self.assertEqual(summary["NUMBER_OF_FIXATIONS"], 4)
            self.assertEqual(summary["AOI_N_CLUSTERS"], 2)
            self.assertTrue((root / "results" / "01" / "01_fixations.csv").is_file())
            self.assertTrue((root / "results" / "01" / "aoi" / "dbscan_summary.csv").is_file())
            self.assertGreaterEqual(len(categories), 1)

    def test_cli_agglomerative_parameters_reach_detector_and_metadata(self):
        cases = [
            (["--agg-profile", "thesis-comparison"], 40, "average", 2),
            (["--aoi-method", "agglomerative"], 30, "complete", 2),
            (["--aoi-method", "agglomerative", "--agg-profile", "thesis-comparison",
              "--distance-threshold", "55", "--linkage", "single", "--min-cluster-size", "3"],
             55, "single", 3),
        ]
        for flags, distance, linkage, size in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                write_raw_trial(root / "01.txt")
                (root / "results").mkdir()
                with (
                    patch.object(cli, "DATA_DIR", root),
                    patch("src.pipeline.OUTPUT_DIR", root / "results"),
                    patch("sys.argv", ["main.py", "01", *flags]),
                    patch("builtins.print"),
                    patch("src.aoi.runner.detect_aois_agglomerative",
                          wraps=detect_aois_agglomerative) as detector,
                ):
                    cli.main()
                expected = {"distance_threshold_px": distance, "linkage": linkage,
                            "min_cluster_size": size}
                detector.assert_called_once()
                self.assertEqual(detector.call_args.kwargs, expected)
                path = root / "results/01/aoi/agglomerative_metadata.json"
                metadata = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(metadata["method"], "agglomerative")
                self.assertEqual(metadata["parameters"], expected)

    def test_cli_rejects_agglomerative_profile_with_another_method(self):
        for method in ("dbscan", "gmm"):
            with (
                self.subTest(method=method),
                patch("sys.argv", ["main.py", "--agg-profile", "thesis-comparison",
                                   "--aoi-method", method]),
                patch("sys.stderr", new_callable=io.StringIO),
                patch.object(cli, "process_all_participants") as process,
            ):
                with self.assertRaises(SystemExit) as error:
                    cli.main()
                self.assertEqual(error.exception.code, 2)
                process.assert_not_called()

    def test_save_writes_method_specific_files_without_overwriting_fixations(self):
        import src.pipeline as pipeline
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pid = "01"
            fixdir = root / pid
            fixdir.mkdir(parents=True)
            source = fixdir / f"{pid}_fixations.csv"
            df = fixture_fixations().drop(columns="PARTICIPANT_ID")
            df.to_csv(source, index=False)
            original_bytes = source.read_bytes()
            with patch.object(pipeline, "OUTPUT_DIR", root):
                for method, (_, params) in METHODS.items():
                    with self.subTest(method=method):
                        stats = process_aoi_from_saved_fixations(pid, method=method, aoi_parameters=params)
                        self.assertEqual(stats["AOI_METHOD"], method)
                        for suffix in ("fixations.csv", "summary.csv", "metadata.json"):
                            self.assertTrue((fixdir / "aoi" / f"{method}_{suffix}").exists())
                        metadata = json.loads((fixdir / "aoi" / f"{method}_metadata.json").read_text())
                        self.assertEqual(metadata["method"], method)
                        self.assertEqual(metadata["n_fixations"], len(df))
            self.assertEqual(source.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
