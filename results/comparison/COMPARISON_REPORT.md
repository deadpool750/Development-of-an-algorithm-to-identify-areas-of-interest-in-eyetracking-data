# AOI algorithm comparison — summary

Participants analyzed: **36**  
Trials with at least one I-DT fixation: **3456**  
I-DT fixations: **48797**

## Configuration

| Method | Settings |
|---|---|
| DBSCAN | `{"eps_px": 20.0, "min_samples": 2}` |
| Agglomerative | `{"distance_threshold_px": 40.0, "linkage": "average", "min_cluster_size": 2}` |
| GMM | `{"max_components": 6, "covariance_type": "diag", "min_cluster_size": 2, "min_confidence": 0.0, "reg_covar": 1.0, "n_init": 3, "random_state": 42}` |

## Global metrics

| Method | Mean AOIs/trial | Assigned [%] | One-AOI trials [%] | Silhouette eligible [%] | Median silhouette* |
|---|---:|---:|---:|---:|---:|
| DBSCAN | 2.76 | 89.41 | 28.07 | 69.76 | 0.674 |
| Agglomerative | 2.70 | 96.33 | 29.72 | 69.44 | 0.620 |
| GMM | 2.02 | 96.12 | 34.95 | 64.50 | 0.634 |

*Silhouette is computed for assigned fixations only and only when at least two and fewer than N clusters exist. It is therefore not directly comparable without the coverage and eligibility rates.*

## Interpretation safeguards

- All metrics here describe clustering behavior; **none measures ground-truth AOI accuracy**.
- DBSCAN's noise is density-based, whereas Agglomerative and GMM reject small clusters after fitting; lower noise alone is not superiority.
- ARI measures agreement between algorithms (including noise -1), not accuracy.
- GMM selects its Gaussian component count by BIC only within the tested GMM models. BIC scores cannot be used to rank DBSCAN or Agglomerative.
- Trial counts include only trials present in saved fixation CSVs; trials with no I-DT fixations cannot be recovered from these inputs.
- Silhouette and spatial compactness are internal measures; small/tight clusters may not coincide with actual stimulus AOIs.
- Stability under jitter quantifies robustness, not correctness; even one incorrect cluster can appear perfectly stable.

## Files to inspect

- `overview.png`: global descriptive metrics.
- `by_fixation_count.png`: behavior for short and long trials.
- `by_stimulus_category.png`: behavior by stimulus type.
- `pairwise_agreement.png`: pairwise agreement (not accuracy).
- `trial_disagreements.csv`: lowest pairwise agreement trials to review.
- `gmm_components_distribution.png`: GMM BIC component selection.
- `stability_comparison.png`: present only with `--stability`.
