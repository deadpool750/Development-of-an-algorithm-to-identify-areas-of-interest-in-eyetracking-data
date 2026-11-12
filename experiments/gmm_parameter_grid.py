"""Sensitivity analysis using the project's actual GMM implementation.

Run from the project root: python tests/gmm_parameter_grid.py --input output
Does not change pipeline settings, coordinates or existing outputs.
No configuration is automatically declared best or written to config.py.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

BASE = dict(max_components=6, covariance_type="diag", min_cluster_size=2,
            min_confidence=0.0, reg_covar=1.0, n_init=3, random_state=42)


def configurations(mode="standard"):
    configs = [("baseline", "baseline", BASE.copy())]
    seen = {json.dumps(BASE, sort_keys=True)}

    def add(name, family, **changes):
        params = dict(BASE, **changes)
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            configs.append((name, family, params))
            seen.add(key)

    for covariance in ("diag", "full"):
        for cap in (4, 6, 8, 10):
            add(f"structure_{covariance}_{cap}", "structure",
                covariance_type=covariance, max_components=cap)
    for key, values in {
        "reg_covar": (0.01, 0.1, 10.0),
        "n_init": (1, 5, 10),
        "min_cluster_size": (1, 3),
        "min_confidence": (0.6, 0.8),
    }.items():
        for value in values:
            add(f"{key}_{value}", key, **{key: value})
    if mode == "extended":
        for covariance in ("tied", "spherical"):
            add(f"covariance_{covariance}", "covariance_type", covariance_type=covariance)
        for seed in (0, 7, 123):
            add(f"seed_{seed}", "random_state", random_state=seed)
    return configs


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs(root, participants=None):
    found = {}
    for path in sorted(root.rglob("*_fixations.csv")):
        match = re.fullmatch(r"(\d+)_fixations\.csv", path.name)
        if not match:
            continue
        pid = int(match[1])
        if participants and pid not in participants:
            continue
        if pid in found:
            raise ValueError(f"Duplicate participant {pid}: {found[pid]} and {path}")
        found[pid] = path
    if participants and set(participants) - set(found):
        raise ValueError(f"Missing participants: {sorted(set(participants)-set(found))}")
    if not found:
        raise ValueError(f"No XX_fixations.csv files under {root}")
    tables, manifests = [], []
    for pid, path in sorted(found.items()):
        df = pd.read_csv(path)
        required = {"TRIAL_INDEX", "FIXATION_X", "FIXATION_Y"}
        if required - set(df):
            raise ValueError(f"{path}: missing {required-set(df)}")
        if "PARTICIPANT_ID" in df:
            pids = pd.to_numeric(df.PARTICIPANT_ID, errors="coerce")
            if pids.isna().any() or not pids.eq(pid).all():
                raise ValueError(f"Participant IDs disagree with filename: {path}")
        df["PARTICIPANT_ID"] = pid
        df["TRIAL_INDEX"] = pd.to_numeric(df.TRIAL_INDEX, errors="raise")
        if not np.isfinite(df.TRIAL_INDEX).all():
            raise ValueError(f"Invalid trial identifiers: {path}")
        for col in ("FIXATION_X", "FIXATION_Y"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "FIXATION_ID" in df:
            present = df.FIXATION_ID.notna()
            if df.loc[present].duplicated(["TRIAL_INDEX", "FIXATION_ID"]).any():
                raise ValueError(f"Duplicate fixation IDs: {path}")
        tables.append(df)
        manifests.append(dict(path=str(path.resolve()), sha256=digest(path), rows=len(df)))
    return pd.concat(tables, ignore_index=True), manifests


def evaluate(detector, trial, params):
    start = time.perf_counter()
    labelled, summary = detector(trial.copy(deep=True), **params)
    elapsed = time.perf_counter() - start
    if len(labelled) != len(trial):
        raise ValueError("Detector changed row count")
    coords = trial[["FIXATION_X", "FIXATION_Y"]].to_numpy(float)
    returned = labelled[["FIXATION_X", "FIXATION_Y"]].to_numpy(float)
    if not np.allclose(coords, returned, equal_nan=True, rtol=0, atol=0):
        raise ValueError("Detector changed input order or coordinates")
    valid = np.isfinite(coords).all(axis=1)
    if not np.array_equal(valid, labelled.AOI_STATUS.ne("invalid").to_numpy()):
        raise ValueError("Unexpected detector validity mask")
    labels = labelled.AOI_ID.to_numpy(int)
    assigned = valid & (labels >= 0)
    n = int(valid.sum())
    k_values = labelled.GMM_N_COMPONENTS.dropna()
    k = int(k_values.iloc[0]) if len(k_values) else np.nan
    bic_values = labelled.GMM_BIC.dropna()
    bic = float(bic_values.iloc[0]) if len(bic_values) else np.nan
    unique = len(np.unique(coords[valid], axis=0))
    feasible = min(params["max_components"], n // params["min_cluster_size"], unique)
    aois = len(np.unique(labels[assigned]))
    silhouette = np.nan
    if 2 <= aois < assigned.sum():
        silhouette = silhouette_score(coords[assigned], labels[assigned])
    row = dict(status="ok", n_valid=n, n_assigned=int(assigned.sum()), n_aois=aois,
               selected_k=k, feasible_k=feasible, bic=bic, silhouette=silhouette,
               seconds=elapsed, fit_available=int(np.isfinite(k)),
               cap_reachable=int(feasible == params["max_components"]),
               hit_global_cap=int(k == params["max_components"]) if np.isfinite(k) else np.nan,
               hit_feasible_cap=int(k == feasible) if np.isfinite(k) else np.nan)
    return row, labels, valid


def summarise(rows):
    ok = rows[rows.status.eq("ok")]
    paired = ok[ok.ari_vs_baseline.notna()]
    n = ok.n_valid.sum()
    fitted = ok[ok.fit_available.eq(1)]
    reachable = fitted[fitted.cap_reachable.eq(1)]
    return dict(n_trials=len(rows), n_success=len(ok), n_errors=len(rows)-len(ok),
                n_fitted=len(fitted), n_valid=int(n), n_assigned=int(ok.n_assigned.sum()),
                assigned_percent=100*ok.n_assigned.sum()/n if n else np.nan,
                mean_aois=ok.n_aois.mean(), median_aois=ok.n_aois.median(),
                single_aoi_percent=100*ok.n_aois.eq(1).mean(),
                no_aoi_percent=100*ok.n_aois.eq(0).mean(),
                silhouette_n=int(ok.silhouette.notna().sum()),
                median_silhouette=ok.silhouette.median(),
                n_paired=len(paired), median_ari_vs_baseline=paired.ari_vs_baseline.median(),
                mean_ari_vs_baseline=paired.ari_vs_baseline.mean(),
                median_delta_bic=ok.delta_bic.dropna().median(),
                n_paired_bic=int(ok.delta_bic.notna().sum()),
                median_delta_aois=paired.delta_aois.median(),
                mean_delta_assigned_pp=paired.delta_assigned_pp.mean(),
                hit_cap_percent_fitted=100*fitted.hit_global_cap.mean(),
                n_cap_reachable=len(reachable),
                hit_cap_percent_reachable=100*reachable.hit_global_cap.mean(),
                median_seconds=ok.seconds.median())


def save_summary(frame, out):
    participant = []
    for (name, pid), group in frame.groupby(["configuration", "participant"]):
        participant.append(dict(configuration=name, participant=pid, **summarise(group)))
    pp = pd.DataFrame(participant)
    pp.to_csv(out / "per_participant_metrics.csv", index=False)
    overall = []
    for name, group in frame.groupby("configuration", sort=False):
        result = dict(configuration=name, **summarise(group))
        p = pp[pp.configuration.eq(name)]
        result["participant_mean_ari"] = p.mean_ari_vs_baseline.mean()
        result["participant_mean_assignment_percent"] = p.assigned_percent.mean()
        overall.append(result)
    overall = pd.DataFrame(overall)
    overall.to_csv(out / "overall_metrics.csv", index=False)
    fitted = frame[frame.status.eq("ok") & frame.selected_k.notna()]
    fitted.groupby(["configuration", "selected_k"]).size().rename("n_trials").reset_index().to_csv(
        out / "component_distribution.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for field in ("assigned_percent", "mean_aois", "median_silhouette", "mean_ari_vs_baseline", "median_delta_bic"):
        fig, ax = plt.subplots(figsize=(10, max(5, len(overall)*0.28)))
        ax.barh(overall.configuration, overall[field])
        ax.set_xlabel(field.replace("_", " "))
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(out / f"gmm_{field}.png", dpi=180)
        fig.savefig(out / f"gmm_{field}.pdf")
        plt.close(fig)
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, default=Path("results/parameter_grids/gmm"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--participants", nargs="+", type=int)
    parser.add_argument("--trials-per-participant", type=int, default=0,
                        help="0 = all; otherwise seeded random sample, same for every setting")
    parser.add_argument("--mode", choices=("standard", "extended"), default="standard")
    parser.add_argument("--only", nargs="+", help="Configuration IDs; baseline is always included")
    parser.add_argument("--list-configs", action="store_true")
    args = parser.parse_args()
    configs = configurations(args.mode)
    if args.only:
        unknown = set(args.only)-{c[0] for c in configs}
        if unknown:
            parser.error(f"Unknown configurations: {unknown}")
        configs = [c for c in configs if c[0] == "baseline" or c[0] in args.only]
    if args.list_configs:
        for name, family, params in configs:
            print(name, family, json.dumps(params))
        return
    if args.trials_per_participant < 0:
        parser.error("--trials-per-participant must be >= 0")
    sys.path.insert(0, str(args.project_root.resolve()))
    from src.aoi.gmm import detect_aois_gmm
    data, inputs = load_inputs(args.input, args.participants)
    trials = []
    rng = np.random.default_rng(42)
    for pid, participant in data.groupby("PARTICIPANT_ID", sort=True):
        ids = np.sort(participant.TRIAL_INDEX.unique())
        if args.trials_per_participant and len(ids) > args.trials_per_participant:
            ids = np.sort(rng.choice(ids, args.trials_per_participant, replace=False))
        for tid in ids:
            trials.append((pid, tid, participant[participant.TRIAL_INDEX.eq(tid)].reset_index(drop=True)))
    if not trials:
        raise ValueError("No trials to analyse")
    # A fresh run directory prevents accidental replacement of earlier evidence.
    out = args.output / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs,
                    configurations=[dict(id=n, family=f, **p) for n, f, p in configs],
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, implementation=str(inspect.getfile(detect_aois_gmm)),
                    implementation_sha256=digest(inspect.getfile(detect_aois_gmm)),
                    script_sha256=digest(__file__), trials_per_participant=args.trials_per_participant,
                    selected_trials=[dict(participant=int(p), trial=float(t)) for p,t,_ in trials],
                    baseline=BASE, completed=False, native_threads=1)
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    fields = ("n_assigned n_aois selected_k feasible_k bic silhouette seconds fit_available "
              "cap_reachable hit_global_cap hit_feasible_cap ari_vs_baseline delta_bic "
              "delta_aois delta_assigned_pp").split()
    with threadpool_limits(limits=1):
        for index, (pid, tid, trial) in enumerate(trials, 1):
            baseline = None
            for name, family, params in configs:
                row = dict(configuration=name, family=family, participant=pid, trial=tid, status="pending", error="",
                           n_input=len(trial), n_valid=int(np.isfinite(trial[["FIXATION_X", "FIXATION_Y"]]).all(axis=1).sum()),
                           **{field: np.nan for field in fields})
                try:
                    stats, labels, valid = evaluate(detect_aois_gmm, trial, params)
                    row.update(stats)
                    if name == "baseline":
                        baseline = (stats, labels, valid)
                    if baseline is not None:
                        b, bl, bv = baseline
                        if not np.array_equal(valid, bv):
                            raise ValueError("Validity changed across configurations")
                        if valid.sum() >= 2:
                            row["ari_vs_baseline"] = adjusted_rand_score(bl[valid], labels[valid])
                            row["delta_aois"] = stats["n_aois"]-b["n_aois"]
                            row["delta_assigned_pp"] = 100*(stats["n_assigned"]-b["n_assigned"])/valid.sum()
                        row["delta_bic"] = stats["bic"]-b["bic"]
                except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                rows.append(row)
            pd.DataFrame(rows[-len(configs):]).to_csv(out/"per_trial_metrics.csv", mode="a", header=index==1, index=False)
            if index == 1 or index % 10 == 0 or index == len(trials):
                print(f"{index}/{len(trials)} trials; {len(configs)} settings; {out}", flush=True)
    frame = pd.DataFrame(rows)
    save_summary(frame, out)
    errors = frame[frame.status.eq("error")]
    errors.to_csv(out/"errors.csv", index=False)
    metadata.update(completed=True, n_errors=len(errors), n_trials=len(trials))
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out/"INTERPRETATION.txt").write_text(
        "No automatic winner. Compare coverage, number of AOIs, silhouette eligibility, paired BIC, and errors.\n"
        "BIC differences are paired within the SAME trial; negative delta favours the alternative fitted density.\n"
        "BIC does not validate semantic AOIs; confidence filtering happens after fitting.\n"
        "Changing min_cluster_size ALSO changes the feasible component range in this implementation.\n"
        "ARI includes noise as one label. High agreement is not accuracy; median ARI=1 can hide changed trials.\n"
        "This is parameter sensitivity, not jitter robustness or geometric ground-truth evaluation.\n"
        "Silhouette excludes unassigned fixations and undefined trials. Check silhouette_n.\n"
        "Errors are excluded from descriptive metrics, not counted as noise; compare error counts and n_paired.\n"
        "Coverage is pooled; participant_mean_* gives equal weight to contributing participants.\n"
        "Keep configuration, data hashes and code hash with the results. No historical selection claim is implied.\n",
        encoding="utf-8")
    print(f"Completed: {out}; errors={len(errors)}")


if __name__ == "__main__":
    main()
