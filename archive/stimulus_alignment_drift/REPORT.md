# Gaze-to-stimulus alignment: participant-specific drift audit

## Data

- Input: `stimulus_alignment_audit\alignment_per_participant_trial.csv`; source: `idt`
- Participants analyzed: **36** (excluded: 0)
- Participant/trial records: **857**; held-out (late) trial records: **429**
- Minimum participant trials: 8; minimum fixations per trial: 2
- Split: chronologically earlier **half** of each participant's trials is training; later half is validation.
- Offset estimated only from early trial median Y displacements; no validation trial data are used to choose it.

## Offsets over time

- Median of participant-specific overall vertical offsets: **21.13 px**
- Participants with positive overall median offset: **30/36**
- Median absolute early-to-late offset change: **8.94 px**
- Participants with absolute early-to-late change >= 15 px: **11/36**

## Out-of-sample consistency (late trials)

- Median absolute deviation of held-out trial medians from text center, **without adjustment**: **23.86 px**
- Same measure after subtracting an offset estimated **only on early trials**: **12.13 px**
- Participants whose individual held-out median absolute deviation decreased: **28/36**

These results assess whether an early-trial offset predicts later-trial offsets.
They do **NOT** prove that the participant gazed at glyph centers, that the offset is
caused by a calibration error, or that subtracting this offset is a physically
correct calibration. A visual line of fixations below the glyphs may represent
natural eye behavior and/or systematic recording differences.

## Output files

- `participant_offset_summary.csv`: one row per participant, early/late offsets, drift, test results
- `heldout_per_trial.csv`: record-level changes; **TRAIN_EARLY is not held-out**
- `excluded_participants.csv`: participants with too few eligible trial records
- `early_vs_late.png`: early-vs-late correlation and participant IDs
- `heldout_early_to_late.png`: held-out deviations with/without diagnostic offset
- `offset_heatmap.png`: all observed offsets by participant and trial
- `largest_drift_examples.png`: participants with the strongest early-to-late changes

## Important interpretation limits

- Original gaze coordinates are not modified anywhere.
- Reconstructed stimulus ink center (usually Y=600) is a geometric reference,
  **not independently established eye-tracker calibration ground truth**.
- Training offsets are derived from gaze; this test is a reproducibility check,
  not objective proof of correct fixation-to-stimulus registration.
- Participants, not participant/trial records, are the independent biological units.
- The shift-in-pixels test can be influenced by text type, reading patterns,
  measurement drift and different counts of fixations per trial.
- The diagnosis uses **medians of fixations per trial**, not every raw fixation.
- The report gives descriptive statistics only (no formal hypothesis tests).
