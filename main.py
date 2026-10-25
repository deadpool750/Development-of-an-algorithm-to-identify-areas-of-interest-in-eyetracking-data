"""Project entry point: raw gaze -> I-DT fixations -> AOI detection."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from config import AOI_METHOD, DATA_DIR, OUTPUT_DIR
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
        "--aoi-method", choices=AVAILABLE_AOI_METHODS, default=AOI_METHOD,
        help="AOI algorithm. Other methods will be added in later stages.",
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
    args = parser.parse_args()

    if args.aoi_only and args.no_aoi:
        parser.error("--aoi-only cannot be combined with --no-aoi")
    if args.aoi_only and args.html:
        parser.error("--html is available only when processing raw gaze data")
    if args.no_aoi and (args.eps is not None or args.min_samples is not None):
        parser.error("--eps and --min-samples require AOI detection")

    method = None if args.no_aoi else args.aoi_method
    parameters = {
        k: v for k, v in {
            "eps_px": args.eps,
            "min_samples": args.min_samples,
        }.items() if v is not None
    }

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
