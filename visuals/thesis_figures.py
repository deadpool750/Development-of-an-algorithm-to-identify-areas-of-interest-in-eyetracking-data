"""Generate figures for the engineering thesis.

Run from the repository root:
    python visuals/thesis_figures.py

For each selected trial, export separate full-screen and magnified
views as PDF and PNG files. Gaze coordinates remain unchanged.

"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

from config import SCREEN_WIDTH, SCREEN_HEIGHT
from visuals.visual_compare_eyelink_adjustable import (
    find_font,
    render_stimulus,
)


def configure_style():
    """Apply consistent formatting to all thesis figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def load_samples(path):
    """Load raw samples without changing gaze coordinates."""
    data = pd.read_csv(
        path,
        na_values=[".", "NA", "NaN", ""],
        dtype={"TrialTextShown": "string"},
    )
    data.columns = data.columns.str.strip()

    required = {"TRIAL_INDEX", "TrialTextShown"}
    required.update(
        f"{eye}_GAZE_{axis}"
        for eye in ("LEFT", "RIGHT")
        for axis in ("X", "Y")
    )

    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    for column in required - {"TrialTextShown"}:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

    if data["TRIAL_INDEX"].isna().any():
        raise ValueError("Missing trial identifiers.")

    return data


def select_gaze(trial, requested_eye):
    """Select one eye and retain every finite coordinate pair."""
    coordinates = {}
    valid_masks = {}

    for eye in ("LEFT", "RIGHT"):
        xy = trial[
            [f"{eye}_GAZE_X", f"{eye}_GAZE_Y"]
        ].to_numpy(dtype=float)

        coordinates[eye] = xy
        valid_masks[eye] = np.isfinite(xy).all(axis=1)

    if requested_eye == "auto":
        recorded_eyes = [
            eye
            for eye in coordinates
            if valid_masks[eye].any()
        ]

        if len(recorded_eyes) != 1:
            raise ValueError(
                "Automatic selection requires exactly one recorded eye. "
                "Use --eye left or --eye right."
            )

        eye = recorded_eyes[0]
    else:
        eye = requested_eye.upper()

    points = coordinates[eye][valid_masks[eye]]

    if not len(points):
        raise ValueError(
            f"No finite coordinates for the {eye.lower()} eye."
        )

    omitted = int((~valid_masks[eye]).sum())
    return points, eye, omitted


def create_vector_stimulus(stimulus, text_bbox, font_path):
    """Fit smooth vector lettering to the reconstructed text bounds."""
    font_file, _ = find_font(font_path)

    text_path = TextPath(
        (0, 0),
        stimulus,
        size=40,
        prop=FontProperties(fname=str(font_file)),
        usetex=False,
    )

    bounds = text_path.get_extents()
    if bounds.width <= 0 or bounds.height <= 0:
        raise ValueError(
            f"Cannot construct vector text for stimulus: {stimulus}"
        )

    x0, y0, x1, y1 = text_bbox

    # Preserve the reconstruction's visible dimensions and position.
    # Flip the glyph Y axis to match screen coordinates.
    transform = (
        Affine2D()
        .translate(-bounds.x0, -bounds.y0)
        .scale(
            (x1 - x0) / bounds.width,
            -(y1 - y0) / bounds.height,
        )
        .translate(x0, y1)
    )

    return transform.transform_path(text_path)


def calculate_zoom(points, text_bbox, padding):
    """Include all finite samples and the entire reconstructed stimulus."""
    x0, y0, x1, y1 = text_bbox

    lower = np.minimum(
        points.min(axis=0),
        [x0, y0],
    ) - padding

    upper = np.maximum(
        points.max(axis=0),
        [x1, y1],
    ) + padding

    centre = (lower + upper) / 2

    # Keep short stimuli readable without an excessively tight crop.
    span = np.maximum(
        upper - lower,
        [460.0, 290.0],
    )

    # Preserve equal scaling along the X and Y axes.
    aspect = SCREEN_WIDTH / SCREEN_HEIGHT
    span[1] = max(span[1], span[0] / aspect)
    span[0] = max(span[0], span[1] * aspect)

    return centre - span / 2, centre + span / 2


def draw_panel(ax, text_path, text_bbox, points, lower, upper):
    """Draw vector text and raw gaze samples in screen coordinates."""
    ax.set_facecolor("#CFCFCF")

    # Each figure requires a separate patch instance.
    ax.add_patch(
        PathPatch(
            text_path,
            facecolor="black",
            edgecolor="none",
            antialiased=True,
            zorder=1,
        )
    )

    x0, y0, x1, y1 = text_bbox

    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor="crimson",
            linestyle="--",
            linewidth=1.0,
            zorder=2,
        )
    )

    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=5,
        color="#0072B2",
        alpha=0.30,
        edgecolors="none",
        zorder=3,
    )

    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(upper[1], lower[1])
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("X [px]")
    ax.set_ylabel("Y [px]")
    ax.grid(False)


def plot_dataset_trial(data, trial_id, args):
    """Export separate full-screen and magnified figures for one trial."""
    trial = data.loc[data["TRIAL_INDEX"].eq(trial_id)]

    if trial.empty:
        raise ValueError(f"Trial {trial_id} was not found.")

    stimuli = trial["TrialTextShown"].dropna().unique()

    if len(stimuli) != 1:
        raise ValueError(
            f"Trial {trial_id} must contain exactly one stimulus."
        )

    stimulus = str(stimuli[0])
    points, eye, omitted = select_gaze(trial, args.eye)

    # Reuse the repository's reconstruction method to obtain text bounds.
    # Manual offsets affect only the stimulus, never the gaze coordinates.
    # Reference screenshots are not loaded.
    _, text_bbox, description = render_stimulus(
        stimulus=stimulus,
        width=SCREEN_WIDTH,
        height=SCREEN_HEIGHT,
        font_path=args.font_path,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
        font_dpi=args.font_dpi,
    )

    # Replace the raster lettering with a vector outline.
    text_path = create_vector_stimulus(
        stimulus,
        text_bbox,
        args.font_path,
    )

    lower, upper = calculate_zoom(
        points,
        text_bbox,
        args.zoom_padding,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    stem = (
        f"participant_{args.participant:02d}_"
        f"trial_{trial_id:02d}_dataset"
    )

    views = (
        (
            "full",
            np.array([0, 0]),
            np.array([SCREEN_WIDTH, SCREEN_HEIGHT]),
        ),
        (
            "zoom",
            lower,
            upper,
        ),
    )

    for suffix, view_lower, view_upper in views:
        fig, ax = plt.subplots(
            figsize=(7.2, 4.8),
            layout="constrained",
        )

        draw_panel(
            ax=ax,
            text_path=text_path,
            text_bbox=text_bbox,
            points=points,
            lower=view_lower,
            upper=view_upper,
        )

        # Titles and explanations are provided in the thesis captions.
        try:
            for extension in ("png", "pdf"):
                path = args.output / f"{stem}_{suffix}.{extension}"

                fig.savefig(
                    path,
                    dpi=300,
                    bbox_inches="tight",
                )

                print(f"Saved: {path}")
        finally:
            plt.close(fig)

    outside = int(
        (
            (points[:, 0] < 0)
            | (points[:, 0] >= SCREEN_WIDTH)
            | (points[:, 1] < 0)
            | (points[:, 1] >= SCREEN_HEIGHT)
        ).sum()
    )

    print(
        f"Trial {trial_id}: eye={eye}, "
        f"finite samples={len(points)}, "
        f"omitted={omitted}, "
        f"off-screen samples={outside}"
    )
    print(f"Background: {description}")

    if outside:
        print(
            "Off-screen samples are included in the magnified view "
            "but clipped in the full-screen view."
        )


def generate_dataset_figures(data, args):
    """Generate figures for each selected trial."""
    for trial_id in dict.fromkeys(args.trials):
        plot_dataset_trial(data, trial_id, args)


def load_geometry_module():
    """Use the SAME geometry and eligibility rules as the evaluation script."""
    import importlib.util
    path = ROOT / 'experiments' / 'validate_geometric_aoi.py'
    if not path.is_file():
        raise FileNotFoundError(f'Required geometric evaluation script: {path}')
    name = '_thesis_geometric_reference'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if (module.SCREEN_W, module.SCREEN_H) != (SCREEN_WIDTH, SCREEN_HEIGHT):
        raise ValueError('Screen dimensions differ between config and geometric audit.')
    return module


def save_methods_figure(fig, stem, args):
    args.methods_output.mkdir(parents=True, exist_ok=True)
    try:
        for ext in ('pdf', 'png'):
            target = args.methods_output / f'{stem}.{ext}'
            fig.savefig(target, dpi=300, bbox_inches='tight')
            print(f'Saved: {target}')
    finally:
        plt.close(fig)


def generate_pipeline_figure(data, args):
    """Schematic only: no invented observations or results."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis('off')

    def box(x, y, w, h, text, colour='#E8F1F8'):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                     boxstyle='round,pad=0.06', facecolor=colour,
                     edgecolor='#24465E', linewidth=1.1))
        ax.text(x, y, text, ha='center', va='center', fontsize=10)

    def arrow(a, b):
        ax.annotate('', xy=b, xytext=a,
                    arrowprops=dict(arrowstyle='->', color='#24465E', lw=1.4))

    for y, label in ((9.3, 'Raw gaze samples'),
                     (8.0, 'Preprocessing\nValid samples and preserved timestamps'),
                     (6.7, 'I-DT fixation detection'),
                     (5.4, 'Saved fixation table\nIdentical positions for all methods')):
        box(4, y, 5.0, .85, label)
    for y in (9.3, 8.0, 6.7):
        arrow((4, y-.43), (4, y-.87))
    for x, label in ((1.5, 'DBSCAN'), (4, 'Agglomerative'), (6.5, 'GMM')):
        box(x, 3.8, 2.15, .8, label)
        arrow((4, 4.97), (x, 4.23))
        arrow((x, 3.37), (4, 2.4))
    box(4, 1.85, 5.0, 1.05, 'Evaluation\nCoverage, agreement and stability')
    box(8.4, 1.85, 2.55, 1.05, 'Geometric\nreference', '#FFF1D7')
    arrow((7.06, 1.85), (6.56, 1.85))
    save_methods_figure(fig, 'methods_processing_pipeline', args)


def generate_geometry_figures(data, args):
    import hashlib
    import json
    from PIL import ImageFont
    from matplotlib.lines import Line2D
    audit = load_geometry_module()
    font_file, font_description = audit.find_verdana(args.font_path)
    font = ImageFont.truetype(str(font_file), round(audit.FONT_PT*audit.FONT_DPI/72))
    # An explicit replacement font is allowed for testing, but reported honestly.
    if 'verdana' not in font.getname()[0].lower():
        print('WARNING: explicit font is not Verdana; do not use these as final thesis figures.')
    path = args.fixations or ROOT / 'output' / f'{args.participant:02d}' / f'{args.participant:02d}_fixations.csv'
    df = pd.read_csv(path)
    required = {'TRIAL_INDEX', 'FIXATION_X', 'FIXATION_Y'}
    if required-set(df):
        raise ValueError(f'{path}: missing columns {sorted(required-set(df))}')
    if 'PARTICIPANT_ID' in df:
        ids = pd.to_numeric(df.PARTICIPANT_ID, errors='coerce')
        if ids.isna().any() or not ids.eq(args.participant).all():
            raise ValueError('Fixation table participant does not match --participant.')
    trial = df[pd.to_numeric(df.TRIAL_INDEX, errors='raise').eq(args.method_trial)].copy()
    if trial.empty:
        raise ValueError(f'No saved fixations for trial {args.method_trial}.')
    if 'FIXATION_ID' in trial and trial.FIXATION_ID.dropna().duplicated().any():
        raise ValueError('Duplicate fixation identifiers in selected trial.')
    texts = (trial.TrialTextShown.dropna().astype(str).unique()
             if 'TrialTextShown' in trial else [])
    if len(texts) != 1:
        raw_path = args.input or ROOT / 'data' / f'{args.participant:02d}.txt'
        raw = pd.read_csv(raw_path, usecols=['TRIAL_INDEX', 'TrialTextShown'])
        texts = raw.loc[pd.to_numeric(raw.TRIAL_INDEX).eq(args.method_trial), 'TrialTextShown'].dropna().astype(str).unique()
    if len(texts) != 1 or not str(texts[0]).strip():
        raise ValueError('Selected trial must have exactly one nonempty stimulus string.')
    stimulus = str(texts[0])
    points = trial[['FIXATION_X', 'FIXATION_Y']].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if not len(points):
        raise ValueError('No finite fixation centres in selected trial.')
    geometry = audit.build_geometry_function(font)(stimulus, 1)
    x0, y0, x1, y1 = geometry.bbox
    background = audit.make_background(stimulus, font)
    tau = args.vertical_tolerance
    labels0 = audit.reference_labels(points[:, 0], points[:, 1], geometry, 0)
    labels1 = audit.reference_labels(points[:, 0], points[:, 1], geometry, tau)
    lower, upper = calculate_zoom(points, (x0, y0-tau, x1, y1+tau), args.zoom_padding)
    colours = plt.get_cmap('tab10')

    def canvas(margin, show_points, labels=None):
        fig, ax = plt.subplots(figsize=(8.0, 4.8), layout='constrained')
        ax.imshow(background, extent=(0, SCREEN_WIDTH, SCREEN_HEIGHT, 0),
                  origin='upper', interpolation='nearest', zorder=0)
        for i, gid in enumerate(geometry.char_group_ids):
            a, b = geometry.char_edges[i:i+2]
            colour = colours(gid % 10)
            ax.add_patch(Rectangle((a, y0-margin), b-a, y1-y0+2*margin,
                                  facecolor=colour, edgecolor=colour, alpha=.18, lw=1.2))
            ax.plot([a, a], [y0-margin, y1+margin], color=colour, lw=1)
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                              edgecolor='#333333', ls='--', lw=1))
        ax.add_patch(Rectangle((x0, y0-margin), x1-x0, y1-y0+2*margin,
                              fill=False, edgecolor='#0072B2', lw=1.3))
        if show_points:
            eligible = labels >= 0
            ax.scatter(points[eligible, 0], points[eligible, 1], s=35,
                       c='#0072B2', edgecolors='white', linewidths=.6, zorder=4)
            ax.scatter(points[~eligible, 0], points[~eligible, 1], s=36,
                       c='#D55E00', marker='x', linewidths=1.3, zorder=4)
            handles = [Line2D([], [], marker='o', ls='', color='#0072B2', label=f'Eligible ({eligible.sum()})'),
                       Line2D([], [], marker='x', ls='', color='#D55E00', label=f'Outside reference ({(~eligible).sum()})')]
            ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=2, frameon=False)
            ax.set_title(f'Participant {args.participant:02d}, trial {args.method_trial} | vertical margin: {margin:g} px per side', fontsize=10, pad=35)
        else:
            ax.set_title(f'One-character geometric partition | stimulus: {stimulus}', fontsize=11)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(upper[1], lower[1])
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('X [px]')
        ax.set_ylabel('Y [px]')
        return fig

    save_methods_figure(canvas(0, False), 'methods_geometric_partition', args)
    save_methods_figure(canvas(0, True, labels0), 'methods_geometry_no_tolerance', args)
    save_methods_figure(canvas(tau, True, labels1), 'methods_geometry_vertical_tolerance', args)
    metadata = dict(participant=args.participant, trial=args.method_trial, stimulus=stimulus,
                    fixation_file=str(path), fixation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    geometry_script=str(ROOT/'experiments'/'validate_geometric_aoi.py'),
                    geometry_sha256=hashlib.sha256((ROOT/'experiments'/'validate_geometric_aoi.py').read_bytes()).hexdigest(),
                    font=str(font_file), font_description=font_description, font_family=font.getname()[0],
                    font_size_px=font.size, dpi_assumption=audit.FONT_DPI, group_size=1,
                    vertical_tolerance_per_side=tau, finite_fixations=len(points),
                    omitted_nonfinite=int((~valid).sum()), eligible_zero=int((labels0>=0).sum()),
                    eligible_expanded=int((labels1>=0).sum()), text_bbox=list(geometry.bbox),
                    x_limits=[float(lower[0]), float(upper[0])], y_limits=[float(upper[1]), float(lower[1])])
    (args.methods_output/'methods_geometry_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Geometric coverage: {sum(labels0>=0)}/{len(points)} -> {sum(labels1>=0)}/{len(points)}')
    if np.array_equal(labels0>=0, labels1>=0):
        print('NOTE: tolerance does not change eligibility in this trial. Choose another --method-trial if needed.')


def generate_methods_figures(data, args):
    generate_geometry_figures(None, args)
    generate_pipeline_figure(None, args)


# Registered figure groups.
FIGURE_GENERATORS = {
    "dataset": generate_dataset_figures,
    "pipeline": generate_pipeline_figure,
    "geometry": generate_geometry_figures,
    "methods": generate_methods_figures,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--participant",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--trials",
        nargs="+",
        type=int,
        default=[1, 2],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "figs",
    )
    parser.add_argument(
        "--figure",
        choices=["all", *FIGURE_GENERATORS],
        default="dataset",
    )
    parser.add_argument(
        "--eye",
        choices=["auto", "left", "right"],
        default="auto",
    )

    # Dataset-only display options; geometry uses the audit unchanged.
    parser.add_argument(
        "--offset-x",
        type=float,
        default=0.0,
        help="Horizontal stimulus offset in pixels; positive moves right.",
    )
    parser.add_argument(
        "--offset-y",
        type=float,
        default=0.0,
        help="Vertical stimulus offset in pixels; positive moves down.",
    )
    parser.add_argument(
        "--font-dpi",
        type=float,
        default=96.0,
        help="Assumed DPI for converting the stimulus font size to pixels.",
    )
    parser.add_argument(
        "--font-path",
        default=None,
        help="Optional path to a font file.",
    )
    parser.add_argument(
        "--zoom-padding",
        type=float,
        default=25.0,
        help="Minimum margin around text and gaze samples in pixels.",
    )

    parser.add_argument('--methods-output', type=Path, default=ROOT/'figures_methods')
    parser.add_argument('--fixations', type=Path, help='Saved I-DT fixation CSV for the selected participant')
    parser.add_argument('--method-trial', type=int, default=1, help='One trial shared by all three geometric figures')
    parser.add_argument('--vertical-tolerance', type=float, default=30.0, help='Margin on EACH vertical side; chapter captions assume 30')
    args = parser.parse_args()
    if args.method_trial < 1 or not np.isfinite(args.vertical_tolerance) or args.vertical_tolerance <= 0:
        parser.error('Method trial must be positive and vertical tolerance finite and > 0.')
    if args.figure in ('all', 'methods', 'geometry') and (args.offset_x or args.offset_y):
        parser.error('Methods figures use centred geometry. Omit dataset offset arguments.')
    if args.figure in ('all', 'methods', 'geometry') and args.font_dpi != 96:
        parser.error('Geometric evaluation uses 96 DPI; omit --font-dpi for methods figures.')

    if args.participant < 1 or any(t < 1 for t in args.trials):
        parser.error("Participant and trial numbers must be positive.")

    numeric_settings = (
        args.offset_x,
        args.offset_y,
        args.font_dpi,
        args.zoom_padding,
    )

    if not all(np.isfinite(value) for value in numeric_settings):
        parser.error("Rendering parameters must be finite.")

    if args.font_dpi <= 0 or args.zoom_padding <= 0:
        parser.error("Font DPI and zoom padding must be positive.")

    if args.font_path and not Path(args.font_path).is_file():
        parser.error(f"Font file not found: {args.font_path}")

    input_path = args.input or (
        ROOT / "data" / f"{args.participant:02d}.txt"
    )

    try:
        configure_style()
        data = load_samples(input_path) if args.figure in ("dataset", "all") else None

        selected = (
            ["dataset", "methods"]
            if args.figure == "all"
            else [args.figure]
        )

        for name in selected:
            FIGURE_GENERATORS[name](data, args)

    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()