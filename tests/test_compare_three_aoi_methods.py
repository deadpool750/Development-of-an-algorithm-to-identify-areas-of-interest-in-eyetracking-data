"""Tests for final comparison script, including a miniature end-to-end run."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import compare_aoi_methods as compare


def fake_fixations(pid: str):
    rows = []
    for trial in [1, 2, 3]:
        positions = (
            [(110, 110), (112, 110), (114, 111), (116, 111),
             (420, 120), (422, 120), (424, 119), (426, 121)]
            if trial != 3 else [(150, 150)]
        )
        for i, (x, y) in enumerate(positions):
            rows.append({"TRIAL_INDEX": trial, "FIXATION_ID": (trial * 100 + i),
                         "FIXATION_X": x + int(pid) * 2, "FIXATION_Y": y,
                         "DURATION_MS": 120, "TrialTextShown": "unir" if trial == 1 else "limonade"})
    return pd.DataFrame(rows)


class TestComparison(unittest.TestCase):
    def test_fixation_bins(self):
        for n, label in [(1, "01-05"), (5, "01-05"), (6, "06-15"),
                         (15, "06-15"), (16, "16-30"), (30, "16-30"), (31, "31+")]:
            self.assertEqual(compare.fixation_bin(n), label)

    def test_trial_metric_clean_two_cluster_case(self):
        data = fake_fixations("01")
        trial = data.loc[data["TRIAL_INDEX"].eq(1)].reset_index(drop=True)
        labelled, summary = compare.run_method(trial, "DBSCAN", {"eps_px":20, "min_samples":2})
        measurements = compare.trial_metrics(labelled, summary)
        self.assertEqual(measurements["N_AOIS"], 2)
        self.assertEqual(measurements["COVERAGE_PERCENT"], 100)
        self.assertEqual(measurements["SILHOUETTE_ELIGIBLE"], 1)
        self.assertTrue(-1 <= measurements["SILHOUETTE_ASSIGNED_ONLY"] <= 1)
        self.assertEqual(measurements["N_NOISE"], 0)

    def test_single_fixation_silhouette_is_missing(self):
        trial = fake_fixations("01").loc[lambda d: d.TRIAL_INDEX == 3]
        labels, summary = compare.run_method(trial, "DBSCAN", {"eps_px":20, "min_samples":2})
        metrics = compare.trial_metrics(labels, summary)
        self.assertEqual(metrics["SILHOUETTE_ELIGIBLE"], 0)
        self.assertTrue(np.isnan(metrics["SILHOUETTE_ASSIGNED_ONLY"]))

    def test_full_comparison_outputs_and_reproducible_stability(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inp = root / "saved_fixations"
            for pid in ["01", "02"]:
                participant_dir = inp / pid
                participant_dir.mkdir(parents=True)
                fake_fixations(pid).to_csv(participant_dir / f"{pid}_fixations.csv", index=False)
            out = root / "comparison"
            argv = ["--input-dir", str(inp), "--out-dir", str(out),
                    "--stability", "--stability-trials-per-participant", "1",
                    "--stability-repeats", "2", "--seed", "13"]
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(compare, "detect_aois_agglomerative",
                             wraps=compare.detect_aois_agglomerative) as detector,
            ):
                compare.main(argv)
            expected_params = {"distance_threshold_px": 40, "linkage": "average", "min_cluster_size": 2}
            self.assertTrue(detector.called)
            for invocation in detector.call_args_list:
                self.assertEqual(invocation.kwargs, expected_params)
            metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["algorithms"]["Agglomerative"], expected_params)
            expected = ["overall_comparison.csv", "per_participant_comparison.csv",
                        "per_trial_comparison.csv", "pairwise_agreement_per_trial.csv",
                        "pairwise_agreement_summary.csv", "trial_disagreements.csv",
                        "by_fixation_count.csv", "by_stimulus_category.csv",
                        "gmm_components_distribution.csv", "stability_per_trial.csv",
                        "stability_summary.csv", "COMPARISON_REPORT.md", "run_metadata.json",
                        "overview.png", "by_fixation_count.png", "by_stimulus_category.png",
                        "pairwise_agreement.png", "gmm_components_distribution.png",
                        "stability_comparison.png"]
            for name in expected:
                with self.subTest(file=name):
                    self.assertTrue((out / name).is_file())
                    self.assertGreater((out / name).stat().st_size, 0)
            overall = pd.read_csv(out / "overall_comparison.csv")
            trials = pd.read_csv(out / "per_trial_comparison.csv")
            pairs = pd.read_csv(out / "pairwise_agreement_per_trial.csv")
            st = pd.read_csv(out / "stability_summary.csv")
            self.assertEqual(set(overall["METHOD"]), {"DBSCAN", "Agglomerative", "GMM"})
            self.assertEqual(overall["N_TRIALS"].tolist(), [6, 6, 6] if overall.METHOD.tolist() == list(compare.METHODS) else [6]*3)
            self.assertEqual(len(trials), 18)  # 2 participants x 3 trials x 3 methods
            self.assertEqual(len(pairs), 18)   # 3 pairwise methods per trial
            self.assertEqual(len(st), 3)
            self.assertEqual(set(trials["CATEGORY"]), {"Short - Words", "Long - Words"})
            report = (out / "COMPARISON_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("ground-truth AOI accuracy", report)

    def test_explicit_agglomerative_comparison_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inp = root / "fixations"
            (inp / "01").mkdir(parents=True)
            trial = fake_fixations("01").loc[lambda df: df.TRIAL_INDEX == 1]
            trial.to_csv(inp / "01/01_fixations.csv", index=False)
            out = root / "comparison"
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch("matplotlib.figure.Figure.savefig"),
                patch.object(compare, "detect_aois_agglomerative",
                             wraps=compare.detect_aois_agglomerative) as detector,
            ):
                compare.main(["--input-dir", str(inp), "--out-dir", str(out),
                              "--agg-distance", "65", "--agg-linkage", "single"])
            expected = {"distance_threshold_px": 65, "linkage": "single", "min_cluster_size": 2}
            detector.assert_called_once()
            self.assertEqual(detector.call_args.kwargs, expected)
            metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["algorithms"]["Agglomerative"], expected)


if __name__ == "__main__":
    unittest.main()
