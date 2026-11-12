# Real eye-tracking: reconstructed geometric AOI audit

- Participants: **36**; participant/trials: **3456**.
- Font: **Windows Verdana**, 40 pt, assumed 96 DPI, screen 1920 × 1200.
- Stimulus center (960, 600), NO manual offset, original gaze coordinates unchanged.
- Geometric groups: **[1, 2, 3]** consecutive alphanumeric characters per AOI.
- Vertical tolerances ± **[0, 10, 20, 30, 40, 50] px**; no horizontal margin.
- Labels: `auto` (saved labels used only if data and parameter metadata match).
- Algorithm settings: DBSCAN eps20/min_samples2, Agglomerative average40/min_cluster_size2, GMM diag/BIC/max6.

## Key outputs

`summary_by_tolerance.csv` contains participant-macro ARI and pairwise F1, weighted geometric coverage,
assignment share inside the geometric ROI, and numbers of valid trials for ARI.

| Group size | Tolerance Y | Method | Geometric coverage (%) | Mean participant ARI | Pairwise F1 | Trials with ARI |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 0 | DBSCAN | 44.3 | 0.520 | 0.701 | 1727 |
| 1 | 0 | Agglomerative | 44.3 | 0.511 | 0.695 | 1727 |
| 1 | 0 | GMM | 44.3 | 0.334 | 0.542 | 1727 |
| 1 | 10 | DBSCAN | 61.4 | 0.524 | 0.699 | 2266 |
| 1 | 10 | Agglomerative | 61.4 | 0.508 | 0.688 | 2266 |
| 1 | 10 | GMM | 61.4 | 0.359 | 0.554 | 2266 |
| 1 | 20 | DBSCAN | 75.0 | 0.511 | 0.692 | 2652 |
| 1 | 20 | Agglomerative | 75.0 | 0.492 | 0.679 | 2652 |
| 1 | 20 | GMM | 75.0 | 0.365 | 0.558 | 2652 |
| 1 | 30 | DBSCAN | 83.7 | 0.506 | 0.690 | 2838 |
| 1 | 30 | Agglomerative | 83.7 | 0.492 | 0.681 | 2838 |
| 1 | 30 | GMM | 83.7 | 0.374 | 0.566 | 2838 |
| 1 | 40 | DBSCAN | 88.5 | 0.501 | 0.686 | 2919 |
| 1 | 40 | Agglomerative | 88.5 | 0.486 | 0.679 | 2919 |
| 1 | 40 | GMM | 88.5 | 0.372 | 0.566 | 2919 |
| 1 | 50 | DBSCAN | 91.1 | 0.502 | 0.686 | 2959 |
| 1 | 50 | Agglomerative | 91.1 | 0.487 | 0.678 | 2959 |
| 1 | 50 | GMM | 91.1 | 0.374 | 0.566 | 2959 |

## How to interpret

- This measures agreement with a PREDEFINED SPATIAL PARTITION of reconstructed text, not accuracy against known visual-attention ground truth.
- The same real I-DT fixation coordinates are used for the three algorithms.
- For a given tolerance, the geometric set of eligible fixations is identical for all three methods.
- Increasing vertical tolerance CHANGES the tested fixation subset; an increased ARI is not by itself proof of better spatial accuracy.
- ARI includes algorithm noise labelled -1 as a single predicted group. Use together with assignment coverage and pairwise F1.
- Trials with fewer than two occupied geometric groups or too few eligible fixations have undefined ARI and are excluded from its average.
- The geometric reference is controlled by arbitrary group size (1, 2, 3... characters). Report sensitivity rather than claiming one granularity is objective.
- User-selected metrics cannot reveal the true areas of attention; eye tracking position uncertainty, typography and participant behavior remain limitations.
- GMM limits detected components to six, so per-character ground truth is not balanced for longer stimuli. Group-size 2 is a pragmatic comparison, not ground truth.

## Outputs

- `per_trial_metrics.csv`: per participant, trial, method, group size and Y margin.
- `geometry_per_trial.csv`: how many real fixations fall in the geometric reference.
- `summary_by_participant.csv`: equal-weight trial summaries within each participant.
- `summary_by_tolerance.csv`: equal-weight participant means, and pooled coverage.
- `01_tolerance_overview.png`, `02_agreement_and_assignment.png`, `03_ari_eligible_trials.png`.
- `examples/*.png`: four-panel geometric reference / three-algorithm comparisons.

## No destructive changes

Existing output/ data, I-DT CSV, EyeLink references and AOI method outputs were never edited.
