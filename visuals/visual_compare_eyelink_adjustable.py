
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


FONT_PT = 40
ASSUMED_DPI = 96
BACKGROUND = (207, 207, 207)


def project_settings():
    try:
        from config import SCREEN_WIDTH, SCREEN_HEIGHT, OUTPUT_DIR
        return int(SCREEN_WIDTH), int(SCREEN_HEIGHT), Path(OUTPUT_DIR)
    except ImportError:
        return 1920, 1200, Path("../output")


def find_idt_csv(participant, output_root, supplied):
    if supplied:
        path = Path(supplied)
        if not path.is_file():
            raise FileNotFoundError(
                f"I-DT file not found: {path}"
            )
        return path

    pid = f"{participant:02d}"

    candidates = [
        output_root / pid / f"{pid}_fixations.csv",
        output_root / f"{pid}_fixations.csv",
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"No I-DT file found for participant {pid}. "
        f"Use --idt-csv."
    )


def load_data(eyelink_csv, idt_csv):
    eye = pd.read_csv(eyelink_csv)
    idt = pd.read_csv(idt_csv)

    required_eye = {
        "PARTICIPANT_ID",
        "TRIAL_INDEX",
        "CURRENT_FIX_X",
        "CURRENT_FIX_Y",
        "CURRENT_FIX_DURATION",
        "STIMULUS",
    }

    required_idt = {
        "TRIAL_INDEX",
        "FIXATION_X",
        "FIXATION_Y",
        "DURATION_MS",
    }

    for name, frame, required in [
        ("EyeLink", eye, required_eye),
        ("I-DT", idt, required_idt),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name}: missing columns {sorted(missing)}"
            )

    for frame, cols in [
        (
            eye,
            [
                "PARTICIPANT_ID",
                "TRIAL_INDEX",
                "CURRENT_FIX_X",
                "CURRENT_FIX_Y",
            ],
        ),
        (
            idt,
            [
                "TRIAL_INDEX",
                "FIXATION_X",
                "FIXATION_Y",
            ],
        ),
    ]:
        for column in cols:
            frame[column] = pd.to_numeric(
                frame[column], errors="coerce"
            )

    return eye, idt


def print_vertical_diagnostics(eye, participant, screen_h):
    """Diagnostic information, NOT an estimate of stimulus position."""
    rows = eye.loc[eye.PARTICIPANT_ID == participant].dropna(
        subset=["CURRENT_FIX_Y"]
    )
    if rows.empty:
        return
    median_y = rows["CURRENT_FIX_Y"].median()
    print(
        f"EyeLink, participant {participant:02d}: median Y={median_y:.1f} px; "
        f"screen center Y={screen_h / 2:.1f} px; "
        f"difference={median_y - screen_h / 2:+.1f} px."
    )
    print("Note: this difference alone does not indicate incorrect stimulus placement.")


def choose_trials(
    eye, idt, participant, explicit_trials, count
):
    if explicit_trials:
        return explicit_trials

    eye_counts = (
        eye.loc[eye.PARTICIPANT_ID == participant]
        .groupby("TRIAL_INDEX")
        .size()
    )

    idt_counts = idt.groupby("TRIAL_INDEX").size()

    trials = eye_counts.index.union(idt_counts.index)

    ranking = pd.DataFrame(index=trials)
    ranking["eye"] = eye_counts.reindex(
        trials, fill_value=0
    )
    ranking["idt"] = idt_counts.reindex(
        trials, fill_value=0
    )

    ranking["delta"] = (
        ranking["idt"] - ranking["eye"]
    ).abs()

    return (
        ranking.sort_values("delta", ascending=False)
        .head(count)
        .index.astype(int)
        .tolist()
    )


def image_for_stimulus(stimulus, images_dir):
    folder = Path(images_dir)

    if not folder.is_dir():
        return None

    extensions = (
        ".png", ".jpg", ".jpeg", ".webp"
    )

    # Image filenames may omit separators.
    compact = "".join(
        char for char in stimulus if char.isalnum()
    )

    for stem in (stimulus, compact):
        for extension in extensions:
            candidate = folder / f"{stem}{extension}"

            if candidate.is_file():
                return candidate

    return None


def find_font(custom_path=None):
    if custom_path:
        font_path = Path(custom_path)

        if not font_path.is_file():
            raise FileNotFoundError(
                f"Nie znaleziono czcionki: {font_path}"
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

    font_path = Path(
        font_manager.findfont("DejaVu Sans")
    )

    return font_path, "DejaVu Sans (fallback)"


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


def find_text_bbox(image, width, height):
    gray = np.asarray(
        image.convert("L")
    )

    h, w = gray.shape

    x0 = int(w * 0.25)
    x1 = int(w * 0.75)
    y0 = int(h * 0.30)
    y1 = int(h * 0.70)

    roi = gray[y0:y1, x0:x1]

    # Black text on a light background.
    ys, xs = np.where(roi < 110)

    if len(xs) == 0:
        return None

    return (
        (xs.min() + x0) * width / w,
        (ys.min() + y0) * height / h,
        (xs.max() + x0 + 1) * width / w,
        (ys.max() + y0 + 1) * height / h,
    )


def make_background(
    stimulus,
    screen_w,
    screen_h,
    images_dir,
    font_path,
    offset_x=0,
    offset_y=0,
    font_dpi=96,
):
    original = image_for_stimulus(
        stimulus, images_dir
    )

    if original:
        with Image.open(original) as opened:
            image = opened.convert("RGB")

        bbox = find_text_bbox(
            image, screen_w, screen_h
        )

        # Scale the source image
        # to the experiment screen resolution.
        if image.size != (screen_w, screen_h):
            image = image.resize(
                (screen_w, screen_h),
                Image.Resampling.LANCZOS,
            )

        description = (
            f"original PNG example: "
            f"{original.name} (rescaled)"
        )

        return image, bbox, description

    # If the original PNG is unavailable,
    # reconstruct the stimulus from its description.
    return render_stimulus(
        stimulus,
        screen_w,
        screen_h,
        font_path,
        offset_x=offset_x,
        offset_y=offset_y,
        font_dpi=font_dpi,
    )


def plot_trial(
    eye_all,
    idt_all,
    participant,
    trial,
    width,
    height,
    images_dir,
    font_path,
    out_dir,
    offset_x=0,
    offset_y=0,
    font_dpi=96,
):
    eye = eye_all[
        (eye_all.PARTICIPANT_ID == participant)
        & (eye_all.TRIAL_INDEX == trial)
    ].copy()

    idt = idt_all[
        idt_all.TRIAL_INDEX == trial
    ].copy()

    if eye.empty and idt.empty:
        print(
            f"Skipped trial {trial}: no fixations found."
        )
        return None

    if not eye.empty:
        stimulus = str(
            eye["STIMULUS"].iloc[0]
        )

    elif "TrialTextShown" in idt:
        stimulus = str(
            idt["TrialTextShown"].iloc[0]
        )

    else:
        raise ValueError(
            "Stimulus name is missing from the data."
        )

    image, bbox, source = make_background(
        stimulus,
        width,
        height,
        images_dir,
        font_path,
        offset_x=offset_x,
        offset_y=offset_y,
        font_dpi=font_dpi,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5.5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    selections = [
        (
            "EyeLink",
            [
                (
                    eye,
                    "CURRENT_FIX_X",
                    "CURRENT_FIX_Y",
                    "#2267b3",
                    "EyeLink",
                )
            ],
        ),
        (
            "I-DT",
            [
                (
                    idt,
                    "FIXATION_X",
                    "FIXATION_Y",
                    "#df6b24",
                    "I-DT",
                )
            ],
        ),
        (
            "Both methods",
            [
                (
                    eye,
                    "CURRENT_FIX_X",
                    "CURRENT_FIX_Y",
                    "#2267b3",
                    "EyeLink",
                ),
                (
                    idt,
                    "FIXATION_X",
                    "FIXATION_Y",
                    "#df6b24",
                    "I-DT",
                ),
            ],
        ),
    ]

    for ax, (panel_title, series) in zip(
        axes, selections
    ):
        # Use screen coordinates.
        # Y increases downward.
        ax.imshow(
            image,
            extent=(0, width, height, 0),
            origin="upper",
            zorder=0,
        )

        # Bounding box around the visible text.
        if bbox is not None:
            x0, y0, x1, y1 = bbox

            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="crimson",
                linestyle="--",
                linewidth=1.3,
                zorder=3,
            )

            ax.add_patch(rect)

        for (
            data,
            xcol,
            ycol,
            color,
            label,
        ) in series:
            if not data.empty:
                ax.scatter(
                    data[xcol],
                    data[ycol],
                    s=26,
                    c=color,
                    alpha=0.67,
                    edgecolors="white",
                    linewidths=0.3,
                    label=label,
                    zorder=4,
                )

        if panel_title == "EyeLink":
            count_text = str(len(eye))

        elif panel_title == "I-DT":
            count_text = str(len(idt))

        else:
            count_text = (
                f"{len(eye)} / {len(idt)}"
            )

        ax.set_title(
            f"{panel_title} (n={count_text})"
        )

        # Use the same viewport
        # for all three panels.
        ax.set_xlim(
            width / 2 - 400,
            width / 2 + 400,
        )

        ax.set_ylim(
            height / 2 + 210,
            height / 2 - 170,
        )

        ax.set_aspect(
            "equal",
            adjustable="box",
        )

        ax.set_xlabel("X [px]")
        ax.grid(False)

        if panel_title == "Both methods":
            ax.legend(loc="upper right")

    axes[0].set_ylabel("Y [px]")

    fig.suptitle(
        f"Participant {participant:02d} | "
        f"Trial {trial} | {stimulus}\n"
        f"{source}",
        fontsize=12,
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = out_dir / (
        f"participant_{participant:02d}_"
        f"trial_{trial:02d}_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")

    if bbox is not None:
        print(
            "Approximate text bounds:",
            tuple(round(v, 1) for v in bbox),
        )

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Spatial comparison of EyeLink and I-DT fixations"
        )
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
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--reference-csv",
        default="eyelink_reference_fixations.csv",
    )

    parser.add_argument(
        "--idt-csv",
        default=None,
    )

    parser.add_argument(
        "--stimuli-dir",
        default="stimuli_examples",
    )

    parser.add_argument(
        "--font-path",
        default=None,
    )

    parser.add_argument(
        "--offset-x", type=float, default=0,
        help="Horizontal reconstruction offset in pixels (+ = right). "
             "Original PNG images are not shifted.",
    )
    parser.add_argument(
        "--offset-y", type=float, default=0,
        help="Vertical reconstruction offset in pixels (+ = down). "
             "This does not establish the true stimulus position.",
    )
    parser.add_argument(
        "--font-dpi", type=float, default=96,
        help="Assumed DPI for converting 40 pt to pixels (default: 96).",
    )
    parser.add_argument(
        "--show-screen-center", action="store_true",
        help=argparse.SUPPRESS,  # Deprecated; accepted for backward compatibility.
    )
    parser.add_argument(
        "--out-dir",
        default="eyelink_visual_comparison",
    )

    args = parser.parse_args()
    if args.font_dpi <= 0:
        parser.error("--font-dpi must be greater than zero")

    screen_w, screen_h, output_root = (
        project_settings()
    )

    reference = Path(args.reference_csv)

    if not reference.is_file():
        parser.error(
            f"EyeLink reference data not found: {reference}"
        )

    idt_csv = find_idt_csv(
        args.participant,
        output_root,
        args.idt_csv,
    )

    eye, idt = load_data(
        reference,
        idt_csv,
    )

    print_vertical_diagnostics(eye, args.participant, screen_h)

    if args.offset_x or args.offset_y:
        print("WARNING: manual reconstruction offsets are for visualization only.")

    trials = choose_trials(
        eye,
        idt,
        args.participant,
        args.trials,
        args.top_n,
    )

    for trial in trials:
        plot_trial(
            eye,
            idt,
            args.participant,
            trial,
            screen_w,
            screen_h,
            args.stimuli_dir,
            args.font_path,
            Path(args.out_dir),
            offset_x=args.offset_x,
            offset_y=args.offset_y,
            font_dpi=args.font_dpi,
        )


if __name__ == "__main__":
    main()
