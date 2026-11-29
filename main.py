"""Project entry point: raw gaze -> I-DT fixations -> AOI detection."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from config import AOI_METHOD, DATA_DIR, OUTPUT_DIR, THESIS_AGGLOMERATIVE_PARAMETERS
from src.aoi.runner import AVAILABLE_AOI_METHODS
from src.pipeline import (
    process_all_participants,
    process_single_file,
    process_aoi_from_saved_fixations,
)


def normalize_participant_id(value: str) -> str:
    """Match the repository's data file convention: 01.txt, 02.txt, ..."""
    value = str(value).strip()
    if not re.fullmatch(r"\d{1,2}", value):
        raise argparse.ArgumentTypeError("Participant must be 1- or 2-digit ID (e.g. 01)")
    return value.zfill(2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Eye-tracking pipeline (preprocessing, I-DT and AOI detection)"
    )
    parser.add_argument(
        "participant", nargs="?", type=normalize_participant_id,
        help="Participant ID such as 01. Omit to process everyone.",
    )
    parser.add_argument("--html", action="store_true", help="Generate existing interactive visualizations")
    parser.add_argument(
        "--aoi-method", choices=AVAILABLE_AOI_METHODS,
        help="AOI algorithm: dbscan, agglomerative or gmm.",
    )
    parser.add_argument(
        "--agg-profile", choices=("thesis-comparison",),
        help="Select agglomerative settings used for the thesis comparison. "
             "Explicit distance, linkage and cluster-size options override the profile.",
    )
    parser.add_argument(
        "--aoi-only", action="store_true",
        help="Use existing output/XX/XX_fixations.csv without recalculating I-DT.",
    )
    parser.add_argument(
        "--no-aoi", action="store_true",
        help="Run only the original preprocessing and I-DT pipeline.",
    )
    parser.add_argument("--eps", type=float, default=None, help="DBSCAN eps radius in pixels")
    parser.add_argument("--min-samples", type=int, default=None, help="DBSCAN min_samples")
    parser.add_argument(
        "--distance-threshold", type=float, default=None,
        help="Agglomerative linkage distance threshold in pixels",
    )
    parser.add_argument(
        "--linkage", choices=("complete", "average", "single"), default=None,
        help="Agglomerative linkage method",
    )
    parser.add_argument(
        "--min-cluster-size", type=int, default=None,
        help="Agglomerative/GMM minimum retained cluster size (small clusters become noise)",
    )
    parser.add_argument("--max-components", type=int, default=None,
                        help="GMM maximum number of components (BIC chooses <= this)")
    parser.add_argument("--covariance-type", choices=("diag", "full", "tied", "spherical"),
                        default=None, help="GMM covariance model")
    parser.add_argument("--min-confidence", type=float, default=None,
                        help="GMM minimum posterior probability for retaining a fixation")
    parser.add_argument("--reg-covar", type=float, default=None,
                        help="GMM positive covariance regularization (px squared)")
    parser.add_argument("--n-init", type=int, default=None,
                        help="GMM EM initializations per component count")
    parser.add_argument("--random-state", type=int, default=None,
                        help="GMM random seed")
    args = parser.parse_args()

    if args.agg_profile and args.aoi_method not in (None, "agglomerative"):
        parser.error("--agg-profile requires the agglomerative method")
    if args.aoi_method is None:
        args.aoi_method = "agglomerative" if args.agg_profile else AOI_METHOD
    if args.aoi_only and args.no_aoi:
        parser.error("--aoi-only cannot be combined with --no-aoi")
    if args.aoi_only and args.html:
        parser.error("--html is available only when processing raw gaze data")
    dbscan_flags = args.eps is not None or args.min_samples is not None
    agglomerative_flags = (
        args.agg_profile is not None or args.distance_threshold is not None or args.linkage is not None
    )
    gmm_flags = any(v is not None for v in (
        args.max_components, args.covariance_type, args.min_confidence,
        args.reg_covar, args.n_init, args.random_state,
    ))
    has_cluster_size_flag = args.min_cluster_size is not None
    if args.no_aoi and (dbscan_flags or agglomerative_flags or gmm_flags or has_cluster_size_flag):
        parser.error("Clustering parameters require AOI detection")
    if args.aoi_method != "dbscan" and dbscan_flags:
        parser.error("--eps and --min-samples are only for dbscan")
    if args.aoi_method != "agglomerative" and agglomerative_flags:
        parser.error("--distance-threshold and --linkage are only for agglomerative")
    if args.aoi_method != "gmm" and gmm_flags:
        parser.error("--max-components, --covariance-type, --min-confidence, --reg-covar, --n-init, --random-state are only for gmm")
    if args.aoi_method == "dbscan" and has_cluster_size_flag:
        parser.error("--min-cluster-size is only for agglomerative or gmm")

    method = None if args.no_aoi else args.aoi_method
    parameters = {
        k: v for k, v in {
            "eps_px": args.eps,
            "min_samples": args.min_samples,
            "distance_threshold_px": args.distance_threshold,
            "linkage": args.linkage,
            "min_cluster_size": args.min_cluster_size,
            "max_components": args.max_components,
            "covariance_type": args.covariance_type,
            "min_confidence": args.min_confidence,
            "reg_covar": args.reg_covar,
            "n_init": args.n_init,
            "random_state": args.random_state,
        }.items() if v is not None
    }
    if args.agg_profile:
        parameters = {**THESIS_AGGLOMERATIVE_PARAMETERS, **parameters}

    if args.aoi_only:
        if args.participant:
            process_aoi_from_saved_fixations(
                args.participant, method=args.aoi_method,
                aoi_parameters=parameters,
            )
        else:
            existing_files = sorted(OUTPUT_DIR.glob("[0-9][0-9]/[0-9][0-9]_fixations.csv"))
            ids = sorted({p.parent.name for p in existing_files if p.stem == f"{p.parent.name}_fixations"})
            if not ids:
                parser.error(f"No saved fixation CSVs found under {OUTPUT_DIR}")
            for participant_id in ids:
                process_aoi_from_saved_fixations(
                    participant_id, method=args.aoi_method,
                    aoi_parameters=parameters,
                )
        return

    if args.participant:
        input_file = DATA_DIR / f"{args.participant}.txt"
        if not input_file.is_file():
            parser.error(f"Participant file not found: {input_file}")
        process_single_file(
            input_file,
            generate_html=args.html,
            aoi_method=method,
            aoi_parameters=parameters,
        )
    else:
        process_all_participants(
            generate_html=args.html,
            aoi_method=method,
            aoi_parameters=parameters,
        )


if __name__ == "__main__":
    main()
