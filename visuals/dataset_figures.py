"""Generate separate Dataset figures in figures/dataset (PDF and PNG)."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import SCREEN_WIDTH, SCREEN_HEIGHT

FONT_PT = 40
BACKGROUND = (207, 207, 207)

def find_font(custom_path=None):
    if custom_path:
        font_path = Path(custom_path)

        if not font_path.is_file():
            raise FileNotFoundError(
                f"Font not found: {font_path}"
            )

        return font_path, font_path.stem

    windows_folder = Path(
        os.environ.get("WINDIR", "C:/Windows")
    )

    verdana = windows_folder / "Fonts" / "verdana.ttf"

    if verdana.is_file():
        return verdana, "Verdana"

    from matplotlib import font_manager

    try:
        font_path = Path(
            font_manager.findfont(
                "Verdana",
                fallback_to_default=False,
            )
        )

        if font_path.is_file():
            return font_path, "Verdana"

    except (ValueError, OSError):
        pass

    raise FileNotFoundError("Verdana is required. Supply --font-path to verdana.ttf.")


def render_stimulus(
    stimulus, width, height, font_path, offset_x=0, offset_y=0, font_dpi=96
):
    font_file, font_name = find_font(font_path)

    # Approximate conversion from typographic points to pixels.
    # This is not guaranteed to match the original experiment renderer.
    font_size = round(
        FONT_PT * font_dpi / 72
    )

    font = ImageFont.truetype(
        str(font_file), font_size
    )

    # Draw the text on a mask first
    # to determine the actual character bounds.
    canvas_width = max(
        int(font.getlength(stimulus))
        + 2 * font_size,
        200,
    )

    temp = Image.new(
        "L",
        (canvas_width, 4 * font_size),
        0,
    )

    ImageDraw.Draw(temp).text(
        (font_size, font_size),
        stimulus,
        font=font,
        fill=255,
    )

    ink_bounds = temp.getbbox()

    if ink_bounds is None:
        raise ValueError(
            f"Cannot render stimulus: {stimulus}"
        )

    glyph_mask = temp.crop(ink_bounds)

    # Original screen resolution.
    image = Image.new(
        "RGB",
        (width, height),
        BACKGROUND,
    )

    # Center the visible text.
    x = round(
        (width - glyph_mask.width) / 2 + offset_x
    )

    y = round(
        (height - glyph_mask.height) / 2 + offset_y
    )

    image.paste(
        (0, 0, 0),
        (x, y),
        glyph_mask,
    )

    bbox = (
        x,
        y,
        x + glyph_mask.width,
        y + glyph_mask.height,
    )

    description = (
        f"reconstructed: {font_name} {FONT_PT} pt, "
        f"{font_dpi} DPI (approximation)"
    )
    if offset_x or offset_y:
        description += (
            f" | manual offset X={offset_x:+g}, Y={offset_y:+g} px "
            "(VISUALIZATION ONLY)"
        )

    return image, bbox, description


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
    # Reference screenshots are not loaded.
    _, text_bbox, description = render_stimulus(
        stimulus=stimulus,
        width=SCREEN_WIDTH,
        height=SCREEN_HEIGHT,
        font_path=args.font_path,
        offset_x=0,
        offset_y=0,
        font_dpi=96,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--participant', type=int, default=1)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--trials', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--eye', choices=['auto', 'left', 'right'], default='auto')
    parser.add_argument('--font-path')
    parser.add_argument('--zoom-padding', type=float, default=25)
    parser.add_argument('--output', type=Path, default=ROOT/'figures'/'dataset')
    args = parser.parse_args()
    if args.participant < 1 or any(t < 1 for t in args.trials):
        parser.error('Participant and trial identifiers must be positive.')
    if not np.isfinite(args.zoom_padding) or args.zoom_padding <= 0:
        parser.error('Zoom padding must be finite and positive.')
    try:
        configure_style()
        font_file, _ = find_font(args.font_path)
        if 'verdana' not in ImageFont.truetype(str(font_file), 53).getname()[0].lower():
            print('WARNING: replacement font is for testing only; use Verdana for the thesis.')
        data = load_samples(args.input or ROOT/'data'/f'{args.participant:02d}.txt')
        generate_dataset_figures(data, args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Error: {exc}\n')

if __name__ == '__main__':
    main()
