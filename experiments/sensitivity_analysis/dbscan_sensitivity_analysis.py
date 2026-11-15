"""Sensitivity analysis and Statistica exports for DBSCAN and agglomerative.

Run from the repository root:
    python experiments/sensitivity_analysis/dbscan_sensitivity_analysis.py --participants 1 2

The agglomerative entry point imports run_analysis from this module.
"""

from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from PIL import ImageFont


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.categories import categorize_stimulus
from src.aoi.dbscan import detect_aois_dbscan
from experiments.validate_geometric_aoi import (
    find_verdana,
    build_geometry_function,
    reference_labels,
    FONT_PT,
    FONT_DPI,
)


CATEGORY_INFO = {
    "Short - Words": ("words", "word", "short"),
    "Long - Words": ("words", "word", "long"),
    "Short - Pseudowords": ("words", "pseudoword", "short"),
    "Long - Pseudowords": ("words", "pseudoword", "long"),
    "Short - Numerals with separators": (
        "numerals", "separator", "short"
    ),
    "Long - Numerals with separators": (
        "numerals", "separator", "long"
    ),
    "Short - Numerals without separators": (
        "numerals", "no separator", "short"
    ),
    "Long - Numerals without separators": (
        "numerals", "no separator", "long"
    ),
}

GROUP_SIZES = (1, 2, 3)
RATIO_COLUMNS = [
    f"AOI_RATIO_GROUP_{size}" for size in GROUP_SIZES
]

# Includes straight, typographic and prime-like apostrophes.
APOSTROPHES = "'’‘ʼʻ′‛`´＇"


def resolve_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statistic_label(value):
    """Create an ASCII label for export without changing analysis inputs."""
    value = str(value)

    for apostrophe in APOSTROPHES:
        value = value.replace(apostrophe, "_")

    value = value.translate(str.maketrans({
        "ł": "l", "Ł": "L",
        "ø": "o", "Ø": "O",
        "æ": "ae", "Æ": "AE",
        "œ": "oe", "Œ": "OE",
        "ß": "ss",
    }))

    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        character for character in value
        if not unicodedata.combining(character)
    )
    value = re.sub(r"[^A-Za-z0-9_]", "_", value)
    value = re.sub(r"_+", "_", value)

    if not value or not re.search(r"[A-Za-z0-9]", value):
        raise ValueError(
            f"Cannot create a Statistica label from {value!r}."
        )

    return value


def parameter_settings(method):
    if method == "dbscan":
        return [
            {"MIN_SAMPLES": minimum, "EPS_PX": eps}
            for minimum, eps in product(
                (2, 3, 4), (15, 20, 25)
            )
        ]

    if method == "agglomerative":
        return [
            {
                "LINKAGE": linkage,
                "DISTANCE_THRESHOLD_PX": threshold,
            }
            for linkage, threshold in product(
                ("average", "complete"),
                (20, 30, 40, 50, 60, 80),
            )
        ]

    raise ValueError(f"Unsupported method: {method}")


def factor_columns(method):
    if method == "dbscan":
        return ["MIN_SAMPLES", "EPS_PX"]
    return ["LINKAGE", "DISTANCE_THRESHOLD_PX"]


def load_trials(participants, input_dir):
    trials = []
    inputs = []

    for participant in participants:
        path = (
            input_dir
            / f"{participant:02d}"
            / f"{participant:02d}_fixations.csv"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing fixation file: {path}\n"
                "Use --input-dir to specify the fixation directory."
            )

        frame = pd.read_csv(
            path,
            dtype={"TrialTextShown": "string"},
        )

        required = {
            "TRIAL_INDEX",
            "TrialTextShown",
            "FIXATION_X",
            "FIXATION_Y",
        }
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{path}: missing columns {sorted(missing)}"
            )
        if frame.empty:
            raise ValueError(f"{path}: empty fixation table.")

        if "PARTICIPANT_ID" in frame:
            identifiers = pd.to_numeric(
                frame["PARTICIPANT_ID"], errors="raise"
            )
            if not identifiers.eq(participant).all():
                raise ValueError(
                    f"{path}: inconsistent participant identifiers."
                )

        trial_ids = pd.to_numeric(
            frame["TRIAL_INDEX"], errors="raise"
        )
        if (
            not np.isfinite(trial_ids.to_numpy(float)).all()
            or (trial_ids <= 0).any()
            or (trial_ids % 1 != 0).any()
        ):
            raise ValueError(f"{path}: invalid trial identifiers.")

        frame["TRIAL_INDEX"] = trial_ids.astype(int)

        for trial_id, trial in frame.groupby(
            "TRIAL_INDEX", sort=True
        ):
            trial = trial.copy()

            if trial["TrialTextShown"].isna().any():
                raise ValueError(
                    f"{path}, trial {trial_id}: missing stimulus."
                )

            texts = trial["TrialTextShown"].str.strip().unique()
            if len(texts) != 1 or not str(texts[0]):
                raise ValueError(
                    f"{path}, trial {trial_id}: ambiguous stimulus."
                )

            stimulus = str(texts[0])
            category = categorize_stimulus(stimulus)

            if category not in CATEGORY_INFO:
                raise ValueError(
                    f"Unknown category {category!r} "
                    f"for stimulus {stimulus!r}."
                )

            coordinates = trial[
                ["FIXATION_X", "FIXATION_Y"]
            ].apply(pd.to_numeric, errors="raise")

            xy = coordinates.to_numpy(dtype=float)
            if not np.isfinite(xy).all():
                raise ValueError(
                    f"{path}, trial {trial_id}: "
                    "nonfinite fixation coordinates."
                )

            trial["FIXATION_X"] = xy[:, 0]
            trial["FIXATION_Y"] = xy[:, 1]

            if "FIXATION_ID" in trial:
                fixation_ids = trial["FIXATION_ID"]
                if (
                    fixation_ids.isna().any()
                    or fixation_ids.duplicated().any()
                ):
                    raise ValueError(
                        f"{path}, trial {trial_id}: "
                        "invalid fixation identifiers."
                    )

            family, stimulus_type, length = CATEGORY_INFO[category]

            trials.append({
                "participant": participant,
                "trial_id": int(trial_id),
                "stimulus": stimulus,
                "category": category,
                "family": family,
                "stimulus_type": stimulus_type,
                "length": length,
                "frame": trial,
                "xy": xy,
            })

        inputs.append({
            "path": str(path),
            "sha256": sha256(path),
        })

    categories = {trial["category"] for trial in trials}
    missing_categories = set(CATEGORY_INFO) - categories

    if missing_categories:
        raise ValueError(
            "Missing stimulus categories: "
            + ", ".join(sorted(missing_categories))
        )

    # Require the same observed stimulus set for each participant.
    stimulus_set = {
        (trial["category"], trial["stimulus"])
        for trial in trials
    }

    for participant in participants:
        observed = {
            (trial["category"], trial["stimulus"])
            for trial in trials
            if trial["participant"] == participant
        }
        missing = stimulus_set - observed
        if missing:
            raise ValueError(
                f"Participant {participant}: missing stimuli "
                f"{sorted(missing)}. Check the input cohort."
            )

    return trials, inputs


def prepare_geometry(trials, geometry_function, tolerance):
    for trial in trials:
        trial["geometry"] = {}

        for size in GROUP_SIZES:
            geometry = geometry_function(
                trial["stimulus"], size
            )
            if geometry.n_groups <= 0:
                raise ValueError(
                    "No geometric AOIs for "
                    f"{trial['stimulus']!r}, group size {size}."
                )

            xy = trial["xy"]
            labels = np.asarray(reference_labels(
                xy[:, 0], xy[:, 1], geometry, tolerance
            ))

            trial["geometry"][size] = {
                "N_GEOMETRIC_AOIS": int(geometry.n_groups),
                "N_OCCUPIED_GEOMETRIC_AOIS": int(
                    np.unique(labels[labels >= 0]).size
                ),
                "GEOMETRIC_COVERAGE": float(
                    np.mean(labels >= 0)
                ),
            }


def evaluate(trials, method, settings):
    if method == "agglomerative":
        from src.aoi.agglomerative import (
            detect_aois_agglomerative,
        )

    rows = []

    for simulation, parameters in enumerate(settings, start=1):
        print(
            f"[{simulation}/{len(settings)}] "
            f"{method}: {parameters}",
            flush=True,
        )

        for trial in trials:
            if method == "dbscan":
                labelled, _ = detect_aois_dbscan(
                    trial["frame"].copy(),
                    eps_px=parameters["EPS_PX"],
                    min_samples=parameters["MIN_SAMPLES"],
                )
            else:
                labelled, _ = detect_aois_agglomerative(
                    trial["frame"].copy(),
                    linkage=parameters["LINKAGE"],
                    distance_threshold_px=parameters[
                        "DISTANCE_THRESHOLD_PX"
                    ],
                    min_cluster_size=2,
                )

            labels = labelled["AOI_ID"].to_numpy()
            detected_count = int(
                np.unique(labels[labels >= 0]).size
            )

            for size in GROUP_SIZES:
                reference = trial["geometry"][size]

                rows.append({
                    "SIMULATION": simulation,
                    **parameters,
                    "FAMILY": trial["family"],
                    "CATEGORY": trial["category"],
                    "STIMULUS_TYPE": trial["stimulus_type"],
                    "LENGTH": trial["length"],
                    "STIMULUS": trial["stimulus"],
                    "PARTICIPANT_ID": trial["participant"],
                    "TRIAL_INDEX": trial["trial_id"],
                    "GROUP_SIZE": size,
                    "N_DETECTED_AOIS": detected_count,
                    **reference,
                    "AOI_COUNT_RATIO": (
                        detected_count
                        / reference["N_GEOMETRIC_AOIS"]
                    ),
                })

    return pd.DataFrame(rows)


def aggregate(detail, factors):
    keys = [
        "FAMILY",
        "STIMULUS_TYPE",
        "LENGTH",
        "STIMULUS",
        "SIMULATION",
        *factors,
        "GROUP_SIZE",
    ]

    # Repeated trials first, then equal participant weights.
    participant_results = (
        detail.groupby(
            keys + ["PARTICIPANT_ID"],
            as_index=False,
            sort=False,
        )["AOI_COUNT_RATIO"].mean()
    )

    stimulus_results = (
        participant_results.groupby(
            keys, as_index=False, sort=False
        )["AOI_COUNT_RATIO"].mean()
    )

    return participant_results, stimulus_results


def make_table(stimulus_results, family, factors):
    subset = stimulus_results.loc[
        stimulus_results["FAMILY"].eq(family)
    ]

    index = [
        "STIMULUS_TYPE",
        "LENGTH",
        "STIMULUS",
        "SIMULATION",
        *factors,
    ]

    table = subset.pivot(
        index=index,
        columns="GROUP_SIZE",
        values="AOI_COUNT_RATIO",
    ).reset_index()

    table.columns.name = None
    table = table.rename(columns={
        size: f"AOI_RATIO_GROUP_{size}"
        for size in GROUP_SIZES
    })

    if table[RATIO_COLUMNS].isna().any().any():
        raise ValueError("Incomplete geometric comparison table.")

    table["_TYPE_ORDER"] = table["STIMULUS_TYPE"].map({
        "word": 0,
        "pseudoword": 1,
        "separator": 0,
        "no separator": 1,
    })
    table["_LENGTH_ORDER"] = table["LENGTH"].map({
        "short": 0, "long": 1,
    })

    table = table.sort_values([
        "_TYPE_ORDER",
        "_LENGTH_ORDER",
        "SIMULATION",
        "STIMULUS",
    ])

    return table[[
        "STIMULUS_TYPE",
        "LENGTH",
        "STIMULUS",
        *factors,
        *RATIO_COLUMNS,
    ]].reset_index(drop=True)


def make_statistica_table(table, method):
    converted = table.copy()

    for column in ["STIMULUS_TYPE", "LENGTH", "STIMULUS"]:
        converted[column] = converted[column].map(
            statistic_label
        )

    # Avoid silently merging different original stimulus labels.
    mapping = table[[
        "STIMULUS_TYPE", "LENGTH", "STIMULUS"
    ]].drop_duplicates().copy()

    mapping["STIMULUS_STATISTICA"] = mapping[
        "STIMULUS"
    ].map(statistic_label)

    collision_keys = [
        "STIMULUS_TYPE", "LENGTH", "STIMULUS_STATISTICA"
    ]
    collisions = mapping.duplicated(
        subset=collision_keys, keep=False
    )

    if collisions.any():
        raise ValueError(
            "Different stimuli have identical normalized labels:\n"
            + mapping.loc[collisions].to_string(index=False)
        )

    if method == "dbscan":
        converted["MIN_SAMPLES"] = converted[
            "MIN_SAMPLES"
        ].map(lambda value: f"m{int(value)}")

        converted["EPS_PX"] = converted[
            "EPS_PX"
        ].map(lambda value: f"e{int(value)}")
    else:
        converted["DISTANCE_THRESHOLD_PX"] = converted[
            "DISTANCE_THRESHOLD_PX"
        ].map(lambda value: f"d{int(value)}")

    return converted, mapping


def write_markdown(table, path):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in table.itertuples(index=False, name=None)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(method="dbscan"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--participants", nargs="+", type=int, default=[1]
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--font-path")
    parser.add_argument(
        "--vertical-tolerance", type=float, default=30.0
    )
    args = parser.parse_args()

    if (
        any(value < 1 for value in args.participants)
        or len(set(args.participants)) != len(args.participants)
    ):
        parser.error("Participant identifiers must be positive and unique.")

    if (
        not np.isfinite(args.vertical_tolerance)
        or args.vertical_tolerance < 0
    ):
        parser.error("Vertical tolerance must be finite and nonnegative.")

    input_dir = resolve_path(args.input_dir)
    output_root = resolve_path(
        args.output_dir
        if args.output_dir is not None
        else Path("results") / f"{method}_sensitivity_analysis"
    )

    font_path, font_description = find_verdana(args.font_path)
    font_path = Path(font_path)

    font = ImageFont.truetype(
        str(font_path), round(FONT_PT * FONT_DPI / 72)
    )
    if "verdana" not in font.getname()[0].lower():
        parser.error("Use Verdana to match the geometric reference.")

    trials, inputs = load_trials(
        args.participants, input_dir
    )
    prepare_geometry(
        trials,
        build_geometry_function(font),
        args.vertical_tolerance,
    )

    settings = parameter_settings(method)
    factors = factor_columns(method)
    detail = evaluate(trials, method, settings)

    participant_results, stimulus_results = aggregate(
        detail, factors
    )

    # Prepare all exports before creating the output directory.
    tables = {}
    for family in ("words", "numerals"):
        ordinary = make_table(
            stimulus_results, family, factors
        )
        statistica, mapping = make_statistica_table(
            ordinary, method
        )
        tables[family] = (ordinary, statistica, mapping)

    out = output_root / datetime.now(timezone.utc).strftime(
        "run_%Y%m%dT%H%M%S_%fZ"
    )
    details_dir = out / "details"
    details_dir.mkdir(parents=True, exist_ok=False)

    detail.to_csv(
        details_dir / "per_trial_results.csv",
        index=False, encoding="utf-8-sig",
    )
    participant_results.to_csv(
        details_dir / "per_participant_stimulus_results.csv",
        index=False, encoding="utf-8-sig",
    )
    stimulus_results.to_csv(
        details_dir / "per_stimulus_results.csv",
        index=False, encoding="utf-8-sig",
    )

    for family, (ordinary, statistica, mapping) in tables.items():
        for name, table in (
            (family, ordinary),
            (f"{family}_statistica", statistica),
        ):
            table.to_csv(
                out / f"{name}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            write_markdown(table, out / f"{name}.md")

        mapping.to_csv(
            details_dir / f"{family}_label_mapping.csv",
            index=False, encoding="utf-8-sig",
        )

        print(f"\n{family}_statistica: {len(statistica)} rows")
        print(statistica.head(12).to_string(index=False))

    sources = [
        Path(__file__),
        ROOT / "src" / "categories.py",
        ROOT / "src" / "aoi" / f"{method}.py",
        ROOT / "experiments" / "validate_geometric_aoi.py",
    ]
    if method == "agglomerative":
        sources.append(
            Path(__file__).with_name(
                "agglomerative_sensitivity_analysis.py"
            )
        )

    metadata = {
        "completed": True,
        "method": method,
        "participants": args.participants,
        "settings": settings,
        "fixed_min_cluster_size": (
            2 if method == "agglomerative" else None
        ),
        "group_sizes": list(GROUP_SIZES),
        "vertical_tolerance_per_side": args.vertical_tolerance,
        "n_observed_trials": len(trials),
        "n_model_fits": len(trials) * len(settings),
        "denominator": "All constructed geometric AOIs",
        "aggregation": (
            "Mean trials within participant and stimulus; "
            "then mean participants within stimulus."
        ),
        "statistica_export": {
            "apostrophes": "Replaced with underscore",
            "text": "ASCII letters, digits and underscores",
            "dbscan_min_samples": "m2, m3, m4",
            "dbscan_eps": "e15, e20, e25",
            "agglomerative_threshold": "d20 to d80",
            "csv_separator": ",",
            "csv_decimal": ".",
            "analysis_uses_original_stimulus": True,
        },
        "inputs": inputs,
        "source_hashes": {
            str(path): sha256(path) for path in sources
        },
        "font": str(font_path),
        "font_sha256": sha256(font_path),
        "font_description": font_description,
    }

    (out / "README.md").write_text(
        "# Sensitivity analysis\n\n"
        "words.csv and numerals.csv retain original stimulus labels "
        "and numeric parameters.\n\n"
        "The corresponding *_statistica.csv files use normalized "
        "ASCII labels and categorical parameter codes. "
        "CSV delimiter: comma. Decimal separator: period.\n\n"
        "Normalization affects exports only. Geometry and clustering "
        "use the original inputs. Label mappings are in details/.\n\n"
        "Ratios compare detected AOI counts with all constructed "
        "geometric AOIs. A ratio of 1 means equal counts, "
        "not spatial agreement or detection accuracy.\n\n"
        "Vertical tolerance affects coverage and occupied AOIs, "
        "but not the number of constructed geometric AOIs.\n\n"
        "Repeated trials are averaged within participant and stimulus, "
        "then participants receive equal weight within each stimulus. "
        "The same observations are reused across parameter settings; "
        "these settings are not independent participant samples.\n",
        encoding="utf-8",
    )

    # Completion metadata is written after all result files.
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nFinished. Results saved to:\n{out}")


if __name__ == "__main__":
    run_analysis("dbscan")