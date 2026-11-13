"""Descriptive comparison of saved I-DT fixations and published EyeLink events.

Run from the project root:
    python experiments/eyelink_comparison.py --all
Requires numpy, pandas and matplotlib. No fixation detector is rerun.
Missing trials are excluded, never interpreted as zero detected events.
No event matching, detection accuracy, precision, recall or F1 is calculated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["PARTICIPANT_ID", "TRIAL_INDEX"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_stimulus(value):
    # Preserve case: it can affect rendered stimulus geometry.
    return str(value).strip().replace("′", "'").replace("’", "'")


def load_table(path, reference=False, participant=None):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    duration = "CURRENT_FIX_DURATION" if reference else "DURATION_MS"
    stimulus = "STIMULUS" if reference else "TrialTextShown"
    needed = {"TRIAL_INDEX", duration, stimulus}
    if reference:
        needed.add("PARTICIPANT_ID")
    if needed - set(df):
        raise ValueError(f"{path}: missing columns {sorted(needed - set(df))}")
    if participant is not None:
        if "PARTICIPANT_ID" in df:
            ids = pd.to_numeric(df.PARTICIPANT_ID, errors="raise")
            if not ids.eq(participant).all():
                raise ValueError(f"{path}: participant IDs disagree with filename")
        df["PARTICIPANT_ID"] = participant
    for key in KEYS:
        values = pd.to_numeric(df[key], errors="raise")
        if not (np.isfinite(values) & (values > 0) & (values % 1 == 0)).all():
            raise ValueError(f"{path}: invalid {key}")
        df[key] = values.astype(int)
    event_id = "CURRENT_FIX_INDEX" if reference else "FIXATION_ID"
    if event_id in df:
        ids = pd.to_numeric(df[event_id], errors="coerce")
        if not (np.isfinite(ids) & (ids >= 0) & (ids % 1 == 0)).all():
            raise ValueError(f"{path}: invalid {event_id}")
        df[event_id] = ids
        if df.duplicated(KEYS + [event_id]).any():
            raise ValueError(f"{path}: duplicate event identifiers")
    df["DURATION"] = pd.to_numeric(df[duration], errors="coerce")
    df["TEXT"] = df[stimulus].map(normalize_stimulus)
    return df


def compare_tables(reference, idt, threshold=100.0):
    ref_groups = dict(tuple(reference.groupby(KEYS)))
    idt_groups = dict(tuple(idt.groupby(KEYS)))
    rows = []
    for key in sorted(set(ref_groups) | set(idt_groups)):
        ref, detected = ref_groups.get(key), idt_groups.get(key)
        row = dict(zip(KEYS, key))
        row.update(STATUS="included", REASON="", N_EYELINK_ALL=np.nan,
                   N_EYELINK_FILTERED=np.nan, N_IDT=np.nan,
                   MEDIAN_DURATION_EYELINK_ALL_MS=np.nan,
                   MEDIAN_DURATION_EYELINK_FILTERED_MS=np.nan,
                   MEDIAN_DURATION_IDT_MS=np.nan,
                   N_IDT_BELOW_THRESHOLD=np.nan, STIMULUS_EYELINK="", STIMULUS_IDT="")
        reasons = []
        for name, group in (("EYELINK", ref), ("IDT", detected)):
            if group is None:
                reasons.append(f"missing_{name.lower()}_trial")
                continue
            texts = group.TEXT.unique()
            row[f"STIMULUS_{name}"] = " | ".join(texts)
            if len(texts) != 1 or not texts[0]:
                reasons.append(f"missing_or_ambiguous_{name.lower()}_stimulus")
            if not (np.isfinite(group.DURATION) & group.DURATION.gt(0)).all():
                reasons.append(f"invalid_{name.lower()}_duration")
        if not reasons and ref.TEXT.iloc[0] != detected.TEXT.iloc[0]:
            reasons.append("stimulus_mismatch")
        if reasons:
            row.update(STATUS="excluded", REASON=";".join(reasons))
        else:
            filtered = ref.loc[ref.DURATION >= threshold, "DURATION"]
            row.update(N_EYELINK_ALL=len(ref), N_EYELINK_FILTERED=len(filtered),
                       N_IDT=len(detected),
                       MEDIAN_DURATION_EYELINK_ALL_MS=ref.DURATION.median(),
                       MEDIAN_DURATION_EYELINK_FILTERED_MS=filtered.median(),
                       MEDIAN_DURATION_IDT_MS=detected.DURATION.median(),
                       N_IDT_BELOW_THRESHOLD=int(detected.DURATION.lt(threshold).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(paired):
    rows = []
    for participant, group in paired.groupby("PARTICIPANT_ID"):
        for variant in ("ALL", "FILTERED"):
            ref = group[f"N_EYELINK_{variant}"]
            diff = group.N_IDT - ref
            duration = group.MEDIAN_DURATION_IDT_MS - group[f"MEDIAN_DURATION_EYELINK_{variant}_MS"]
            rows.append(dict(PARTICIPANT_ID=participant, REFERENCE_VARIANT=variant,
                N_PAIRED_TRIALS=len(group), N_EYELINK=int(ref.sum()), N_IDT=int(group.N_IDT.sum()),
                MEAN_COUNT_DIFFERENCE=diff.mean(), MEDIAN_COUNT_DIFFERENCE=diff.median(),
                MEAN_ABSOLUTE_COUNT_DIFFERENCE=diff.abs().mean(),
                DELTA_COUNT_PERCENT=100 * diff.sum() / ref.sum() if ref.sum() else np.nan,
                N_DURATION_PAIRS=int(duration.notna().sum()),
                MEDIAN_TRIAL_MEDIAN_DURATION_DIFFERENCE_MS=duration.median()))
    return pd.DataFrame(rows)


def make_plots(paired, out, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    for variant in ("ALL", "FILTERED"):
        suffix = "all" if variant == "ALL" else "filtered"
        label = "EyeLink (all events)" if variant == "ALL" else f"EyeLink (duration >= {threshold:g} ms)"
        for metric in ("counts", "durations"):
            if metric == "counts":
                x, y = paired[f"N_EYELINK_{variant}"], paired.N_IDT
                xlabel, ylabel = f"{label}: fixation count", "I-DT: fixation count"
            else:
                x, y = paired[f"MEDIAN_DURATION_EYELINK_{variant}_MS"], paired.MEDIAN_DURATION_IDT_MS
                xlabel, ylabel = f"{label}: trial median duration [ms]", "I-DT: trial median duration [ms]"
            valid = np.isfinite(x) & np.isfinite(y)
            fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
            ax.scatter(x[valid], y[valid], s=12, alpha=.3, color="#0072B2", edgecolors="none")
            limit = max(1, float(x[valid].max()) if valid.any() else 1,
                        float(y[valid].max()) if valid.any() else 1) * 1.05
            ax.plot([0, limit], [0, limit], "--", color="0.4", lw=1)
            ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, limit), ylim=(0, limit))
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"One point per paired trial (n={int(valid.sum())})", fontsize=10)
            for ext in ("pdf", "png"):
                fig.savefig(out / f"eyelink_{suffix}_{metric}.{ext}", dpi=300)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--participant", type=int)
    select.add_argument("--all", action="store_true", help="Use the union of reference and saved participant IDs")
    parser.add_argument("--reference", type=Path, default=ROOT / "eyelink_reference_fixations.csv")
    parser.add_argument("--fixations-root", type=Path, default=ROOT / "output")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "eyelink_comparison")
    parser.add_argument("--min-duration-ms", type=float, default=100.0,
                        help="Filter EyeLink only; saved I-DT events remain unchanged")
    args = parser.parse_args()
    if not np.isfinite(args.min_duration_ms) or args.min_duration_ms <= 0:
        parser.error("--min-duration-ms must be finite and positive")
    reference = load_table(args.reference, reference=True)
    found = {}
    for path in sorted(args.fixations_root.glob("*/*_fixations.csv")):
        match = re.fullmatch(r"(\d+)_fixations\.csv", path.name)
        if not match or not path.parent.name.isdigit():
            continue
        pid = int(match[1])
        if pid != int(path.parent.name) or pid in found:
            raise ValueError(f"Ambiguous participant fixation file: {path}")
        found[pid] = path
    participants = sorted(set(reference.PARTICIPANT_ID) | set(found)) if args.all else [args.participant if args.participant is not None else 1]
    if any(pid <= 0 for pid in participants):
        parser.error("Participant IDs must be positive")
    reference = reference[reference.PARTICIPANT_ID.isin(participants)]
    inputs, tables, missing = [], [], []
    for pid in participants:
        if pid not in found:
            missing.append(pid)
            continue
        path = found[pid]
        tables.append(load_table(path, participant=pid))
        inputs.append(dict(participant=int(pid), path=str(path.resolve()), sha256=digest(path)))
    idt = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=KEYS + ["DURATION", "TEXT"])
    report = compare_tables(reference, idt, args.min_duration_ms)
    if report.empty:
        parser.error("No trials found for the selected participants")
    out = args.output_dir / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(completed=False, created_utc=datetime.now(timezone.utc).isoformat(),
        reference=dict(path=str(args.reference.resolve()), sha256=digest(args.reference)),
        inputs=inputs, missing_idt_participants=[int(p) for p in missing],
        selected_participants=[int(p) for p in participants], threshold_ms=args.min_duration_ms,
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script_sha256=digest(__file__),
        matching="Participant and trial IDs plus exact trimmed stimulus with normalized apostrophes; case preserved",
        missing_trial_policy="Exclude: absence in an event table does not establish zero events")
    meta_path = out / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report.to_csv(out / "trial_audit.csv", index=False)
    paired = report[report.STATUS.eq("included")].copy()
    report[report.STATUS.eq("excluded")].to_csv(out / "excluded_trials.csv", index=False)
    if paired.empty:
        parser.exit(2, f"No eligible paired trials. Inspect {out / 'trial_audit.csv'}\n")
    for variant in ("ALL", "FILTERED"):
        paired[f"COUNT_DIFFERENCE_{variant}"] = paired.N_IDT - paired[f"N_EYELINK_{variant}"]
    paired.to_csv(out / "paired_trials.csv", index=False)
    summary = summarize(paired)
    summary.to_csv(out / "participant_summary.csv", index=False)
    make_plots(paired, out, args.min_duration_ms)
    below = int(paired.N_IDT_BELOW_THRESHOLD.sum())
    report_text = f"""# I-DT and EyeLink descriptive comparison

Included trials: {len(paired)}. Excluded observed trials: {len(report)-len(paired)}.
Participants with eligible pairs: {paired.PARTICIPANT_ID.nunique()}.
Missing I-DT participant files: {missing}.
Saved I-DT events below the selected threshold: {below}.

Both reference variants use exactly the same included trial cohort.
ALL retains all reference events. FILTERED retains EyeLink durations >= {args.min_duration_ms:g} ms.
I-DT events are never filtered or recomputed. A zero FILTERED count is genuine
because it is calculated from an observed, nonempty EyeLink trial.
Its duration median is undefined and omitted from duration comparisons.

Missing trials and mismatched, missing or ambiguous stimuli are excluded.
Any invalid duration excludes the entire trial. Trials absent from both event
tables cannot be identified without an independent trial manifest.
This is a complete-case comparison and may not represent excluded trials.

Count differences are I-DT minus EyeLink. Participant duration differences
are medians of paired differences between trial medians, not pooled event medians.
Each plot point is a trial; trials within a participant are not independent.
No inferential significance tests are performed.

EyeLink is a reference detector, not ground truth. Duration filtering does not
equate the detectors' other settings. No event-level matching, accuracy,
precision, recall or F1 is available without reference event timestamps.
"""
    (out / "REPORT.md").write_text(report_text, encoding="utf-8")
    metadata.update(completed=True, included_trials=len(paired), excluded_trials=len(report)-len(paired),
                    included_participants=int(paired.PARTICIPANT_ID.nunique()), idt_below_threshold=below)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Included trials: {len(paired)}; excluded trials: {len(report)-len(paired)}")
    if below:
        print("WARNING: saved I-DT events below the comparison threshold; inspect detector settings.")
    print(f"Saved CSV reports, metadata and 4 separate PDF/PNG figures to:\n{out}")


if __name__ == "__main__":
    main()
