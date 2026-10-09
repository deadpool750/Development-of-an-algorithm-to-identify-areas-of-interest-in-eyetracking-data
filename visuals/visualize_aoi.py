from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.aoi_detection import detect_aois_dbscan

FONT_PT = 40
ASSUMED_DPI = 96
BACKGROUND = (207, 207, 207)


def project_settings():
    try:
        from config import SCREEN_WIDTH, SCREEN_HEIGHT, OUTPUT_DIR
        return int(SCREEN_WIDTH), int(SCREEN_HEIGHT), Path(OUTPUT_DIR)
    except Exception:
        return 1920, 1200, Path('../output')


def find_fixations_csv(participant: int | None, output_root: Path, supplied: str | None) -> Path:
    if supplied:
        path = Path(supplied)
        if not path.is_file():
            raise FileNotFoundError(f'Fixations CSV not found: {path}')
        return path

    if participant is None:
        raise ValueError('Provide --fixations-csv or --participant')

    pid = f'{participant:02d}'
    candidates = [
        output_root / pid / f'{pid}_fixations.csv',
        output_root / f'{pid}_fixations.csv',
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'Could not find I-DT fixations for participant {pid}. Use --fixations-csv.'
    )


def find_font(custom_path: str | None = None):
    if custom_path:
        font_path = Path(custom_path)
        if not font_path.is_file():
            raise FileNotFoundError(f'Font not found: {font_path}')
        return font_path, font_path.stem

    windows_folder = Path(os.environ.get('WINDIR', 'C:/Windows'))
    verdana = windows_folder / 'Fonts' / 'verdana.ttf'
    if verdana.is_file():
        return verdana, 'Verdana'

    from matplotlib import font_manager

    try:
        font_path = Path(font_manager.findfont('Verdana', fallback_to_default=False))
        if font_path.is_file():
            return font_path, 'Verdana'
    except (ValueError, OSError):
        pass

    font_path = Path(font_manager.findfont('DejaVu Sans'))
    return font_path, 'DejaVu Sans (fallback)'


def image_for_stimulus(stimulus: str, images_dir: str | None):
    if not images_dir:
        return None
    folder = Path(images_dir)
    if not folder.is_dir():
        return None

    extensions = ('.png', '.jpg', '.jpeg', '.webp')
    compact = ''.join(char for char in stimulus if char.isalnum())
    for stem in (stimulus, compact):
        for extension in extensions:
            candidate = folder / f'{stem}{extension}'
            if candidate.is_file():
                return candidate
    return None


def render_stimulus(stimulus: str, width: int, height: int, font_path: str | None, offset_x: float, offset_y: float):
    font_file, font_name = find_font(font_path)
    font_size = round(FONT_PT * ASSUMED_DPI / 72)
    font = ImageFont.truetype(str(font_file), font_size)

    canvas_width = max(int(font.getlength(stimulus)) + 2 * font_size, 200)
    temp = Image.new('L', (canvas_width, 4 * font_size), 0)
    draw = ImageDraw.Draw(temp)
    draw.text((font_size, font_size), stimulus, font=font, fill=255)
    ink_bounds = temp.getbbox()
    if ink_bounds is None:
        raise ValueError(f'Cannot render stimulus: {stimulus}')

    glyph_mask = temp.crop(ink_bounds)
    image = Image.new('RGB', (width, height), BACKGROUND)

    x = round((width - glyph_mask.width) / 2 + offset_x)
    y = round((height - glyph_mask.height) / 2 + offset_y)
    image.paste((0, 0, 0), (x, y), glyph_mask)

    bbox = (x, y, x + glyph_mask.width, y + glyph_mask.height)
    description = f'reconstructed stimulus: {font_name} {FONT_PT} pt (approximation)'
    return image, bbox, description


def find_text_bbox(image: Image.Image, width: int, height: int):
    gray = np.asarray(image.convert('L'))
    h, w = gray.shape
    x0 = int(w * 0.20)
    x1 = int(w * 0.80)
    y0 = int(h * 0.25)
    y1 = int(h * 0.75)
    roi = gray[y0:y1, x0:x1]
    ys, xs = np.where(roi < 110)
    if len(xs) == 0:
        return None
    return (
        (xs.min() + x0) * width / w,
        (ys.min() + y0) * height / h,
        (xs.max() + x0 + 1) * width / w,
        (ys.max() + y0 + 1) * height / h,
    )


def make_background(stimulus: str, screen_w: int, screen_h: int, images_dir: str | None, font_path: str | None, offset_x: float, offset_y: float):
    original = image_for_stimulus(stimulus, images_dir)
    if original:
        with Image.open(original) as opened:
            image = opened.convert('RGB')
        bbox = find_text_bbox(image, screen_w, screen_h)
        if image.size != (screen_w, screen_h):
            image = image.resize((screen_w, screen_h), Image.Resampling.LANCZOS)
        description = f'original stimulus image: {original.name} (scaled)'
        return image, bbox, description

    return render_stimulus(stimulus, screen_w, screen_h, font_path, offset_x, offset_y)


def choose_trials(labelled_fixations: pd.DataFrame, aoi_summary: pd.DataFrame, explicit_trials: list[int] | None, top_n: int):
    if explicit_trials:
        return explicit_trials

    base = labelled_fixations.groupby('TRIAL_INDEX').size().rename('N_FIXATIONS').to_frame()
    base['N_CLUSTERED_FIXATIONS'] = labelled_fixations.loc[labelled_fixations['AOI_ID'] >= 0].groupby('TRIAL_INDEX').size()
    base['N_AOIS'] = aoi_summary.groupby('TRIAL_INDEX').size()
    base = base.fillna(0)
    base['NOISE_SHARE'] = 1 - (base['N_CLUSTERED_FIXATIONS'] / base['N_FIXATIONS']).replace([np.inf, -np.inf], np.nan)
    ranked = base.sort_values(['N_AOIS', 'N_CLUSTERED_FIXATIONS', 'N_FIXATIONS'], ascending=[False, False, False])
    return ranked.head(top_n).index.astype(int).tolist()


def compute_zoom_limits(width: int, height: int, text_bbox, trial_points: pd.DataFrame, summary_trial: pd.DataFrame, pad_x: float, pad_y: float):
    xs = []
    ys = []

    if text_bbox is not None:
        x0, y0, x1, y1 = text_bbox
        xs.extend([x0, x1])
        ys.extend([y0, y1])

    if not trial_points.empty:
        xs.extend(pd.to_numeric(trial_points['FIXATION_X'], errors='coerce').dropna().tolist())
        ys.extend(pd.to_numeric(trial_points['FIXATION_Y'], errors='coerce').dropna().tolist())

    if not summary_trial.empty:
        xs.extend(summary_trial['FIXATION_X_MIN'].tolist())
        xs.extend(summary_trial['FIXATION_X_MAX'].tolist())
        ys.extend(summary_trial['FIXATION_Y_MIN'].tolist())
        ys.extend(summary_trial['FIXATION_Y_MAX'].tolist())

    if not xs or not ys:
        return (0, width), (height, 0)

    xmin = max(0, min(xs) - pad_x)
    xmax = min(width, max(xs) + pad_x)
    ymin = max(0, min(ys) - pad_y)
    ymax = min(height, max(ys) + pad_y)

    return (xmin, xmax), (ymax, ymin)


def draw_aoi_panel(ax, image, width: int, height: int, trial_points: pd.DataFrame, summary_trial: pd.DataFrame, text_bbox, cluster_colors: dict[int, tuple], panel_title: str, xlim=None, ylim=None):
    ax.imshow(image, extent=(0, width, height, 0), origin='upper', zorder=0)

    if text_bbox is not None:
        x0, y0, x1, y1 = text_bbox
        rect = Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor='crimson', linestyle='--', linewidth=1.3, zorder=2,
        )
        ax.add_patch(rect)

    clustered = trial_points[trial_points['AOI_ID'] >= 0].copy()
    for aoi_id in sorted(clustered['AOI_ID'].unique()):
        points = clustered[clustered['AOI_ID'] == aoi_id]
        color = cluster_colors[int(aoi_id)]
        ax.scatter(
            points['FIXATION_X'],
            points['FIXATION_Y'],
            s=42,
            c=[color],
            alpha=0.78,
            edgecolors='white',
            linewidths=0.45,
            zorder=4,
        )

    noise = trial_points[trial_points['AOI_STATUS'] == 'noise']
    if not noise.empty:
        ax.scatter(
            noise['FIXATION_X'],
            noise['FIXATION_Y'],
            s=32,
            c='dimgray',
            alpha=0.85,
            marker='x',
            linewidths=1.0,
            zorder=3,
        )

    for _, row in summary_trial.iterrows():
        aoi_id = int(row['AOI_ID'])
        color = cluster_colors[aoi_id]
        rect = Rectangle(
            (row['FIXATION_X_MIN'], row['FIXATION_Y_MIN']),
            row['FIXATION_X_MAX'] - row['FIXATION_X_MIN'],
            row['FIXATION_Y_MAX'] - row['FIXATION_Y_MIN'],
            fill=False,
            edgecolor=color,
            linewidth=1.5,
            alpha=0.95,
            zorder=5,
        )
        ax.add_patch(rect)
        ax.scatter(
            [row['AOI_CENTER_X']], [row['AOI_CENTER_Y']],
            s=110,
            c=[color],
            marker='P',
            edgecolors='black',
            linewidths=0.5,
            zorder=6,
        )
        ax.text(
            row['AOI_CENTER_X'] + 8,
            row['AOI_CENTER_Y'] - 8,
            f"AOI {aoi_id}",
            color='black',
            fontsize=9,
            zorder=7,
            bbox=dict(facecolor='white', alpha=0.70, edgecolor='none', pad=1.5),
        )

    ax.set_title(panel_title)
    if xlim is None:
        ax.set_xlim(0, width)
    else:
        ax.set_xlim(*xlim)
    if ylim is None:
        ax.set_ylim(height, 0)
    else:
        ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X [px]')
    ax.grid(False)


def plot_trial_aoi(
    labelled_fixations: pd.DataFrame,
    aoi_summary: pd.DataFrame,
    participant_id: str,
    trial: int,
    width: int,
    height: int,
    images_dir: str | None,
    font_path: str | None,
    offset_x: float,
    offset_y: float,
    zoom_pad_x: float,
    zoom_pad_y: float,
    out_dir: Path,
):
    trial_points = labelled_fixations[labelled_fixations['TRIAL_INDEX'] == trial].copy()
    summary_trial = aoi_summary[aoi_summary['TRIAL_INDEX'] == trial].copy()
    if trial_points.empty:
        print(f'Skipping trial {trial}: no fixations found.')
        return None

    if 'TrialTextShown' in trial_points.columns and trial_points['TrialTextShown'].notna().any():
        stimulus = str(trial_points.loc[trial_points['TrialTextShown'].notna(), 'TrialTextShown'].iloc[0])
    elif 'TrialTextShown' in summary_trial.columns and summary_trial['TrialTextShown'].notna().any():
        stimulus = str(summary_trial.loc[summary_trial['TrialTextShown'].notna(), 'TrialTextShown'].iloc[0])
    else:
        stimulus = f'Trial {trial}'

    image, text_bbox, source = make_background(stimulus, width, height, images_dir, font_path, offset_x, offset_y)

    aoi_ids = sorted(summary_trial['AOI_ID'].unique()) if not summary_trial.empty else []
    cmap = plt.get_cmap('tab20')
    cluster_colors = {int(aoi_id): cmap(i % 20) for i, aoi_id in enumerate(aoi_ids)}

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=False, layout='constrained')

    draw_aoi_panel(
        axes[0], image, width, height, trial_points, summary_trial, text_bbox, cluster_colors,
        panel_title='Full screen view',
    )
    axes[0].set_ylabel('Y [px]')

    xlim_zoom, ylim_zoom = compute_zoom_limits(width, height, text_bbox, trial_points, summary_trial, zoom_pad_x, zoom_pad_y)
    draw_aoi_panel(
        axes[1], image, width, height, trial_points, summary_trial, text_bbox, cluster_colors,
        panel_title='Zoomed AOI view',
        xlim=xlim_zoom,
        ylim=ylim_zoom,
    )

    legend_handles = [
        Line2D([0], [0], marker='s', linestyle='None', markerfacecolor='none', markeredgecolor='crimson', markeredgewidth=1.3, label='Stimulus bounding box'),
        Line2D([0], [0], marker='P', linestyle='None', color='black', markerfacecolor='white', markeredgecolor='black', label='AOI centroid'),
    ]

    for aoi_id in aoi_ids:
        legend_handles.append(
            Line2D([0], [0], marker='o', linestyle='None', color=cluster_colors[int(aoi_id)], markerfacecolor=cluster_colors[int(aoi_id)], label=f'AOI {int(aoi_id)}')
        )

    if (trial_points['AOI_STATUS'] == 'noise').any():
        legend_handles.append(
            Line2D([0], [0], marker='x', linestyle='None', color='dimgray', label='Noise')
        )

    axes[1].legend(handles=legend_handles, loc='upper right', framealpha=0.92, fontsize=8)

    n_fix = int(len(trial_points))
    n_clustered = int((trial_points['AOI_ID'] >= 0).sum())
    n_noise = int((trial_points['AOI_STATUS'] == 'noise').sum())
    n_aois = int(len(summary_trial))

    fig.suptitle(
        f'Participant {participant_id} | Trial {trial} | {stimulus}\n'
        f'{source} | DBSCAN eps={args_eps_holder[0]:g} px, min_samples={args_min_holder[0]} | '
        f'AOIs={n_aois}, clustered fixations={n_clustered}/{n_fix}, noise={n_noise}',
        fontsize=11,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f'participant_{participant_id}_trial_{int(trial):02d}_aoi_dbscan.png'
    fig.savefig(output_path, dpi=160, facecolor='white')
    plt.close(fig)
    print(f'Saved: {output_path}')
    return output_path


def save_outputs(labelled_fixations: pd.DataFrame, aoi_summary: pd.DataFrame, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    labelled_path = out_dir / f'{stem}_aoi_fixations.csv'
    summary_path = out_dir / f'{stem}_aoi_summary.csv'
    labelled_fixations.to_csv(labelled_path, index=False)
    aoi_summary.to_csv(summary_path, index=False)
    print(f'Saved AOI-labelled fixations: {labelled_path}')
    print(f'Saved AOI summary: {summary_path}')
    return labelled_path, summary_path


args_eps_holder = [25.0]
args_min_holder = [3]


def main():
    parser = argparse.ArgumentParser(description='Visualize data-driven AOIs detected with DBSCAN.')
    parser.add_argument('--participant', type=int, default=None, help='Participant number, e.g. 1 for 01.')
    parser.add_argument('--fixations-csv', default=None, help='Path to a fixations CSV. If omitted, the script looks in output/<participant>/.')
    parser.add_argument('--trials', nargs='+', type=int, default=None, help='Specific trial indices to visualize.')
    parser.add_argument('--top-n', type=int, default=6, help='If --trials is omitted, visualize the top N most informative trials.')
    parser.add_argument('--eps', type=float, default=25.0, help='DBSCAN eps radius in pixels.')
    parser.add_argument('--min-samples', type=int, default=3, help='DBSCAN min_samples parameter.')
    parser.add_argument('--stimuli-dir', default='stimuli_examples', help='Optional directory with original stimulus images.')
    parser.add_argument('--font-path', default=None, help='Optional custom font path for reconstructed stimuli.')
    parser.add_argument('--offset-x', type=float, default=0.0, help='Horizontal offset of reconstructed text in pixels.')
    parser.add_argument('--offset-y', type=float, default=0.0, help='Vertical offset of reconstructed text in pixels.')
    parser.add_argument('--zoom-pad-x', type=float, default=180.0, help='Horizontal padding for the zoomed panel.')
    parser.add_argument('--zoom-pad-y', type=float, default=120.0, help='Vertical padding for the zoomed panel.')
    parser.add_argument('--out-dir', default='aoi_visualizations', help='Output folder for PNG files and optional CSVs.')
    parser.add_argument('--save-csv', action='store_true', help='Also save AOI-labelled fixations and AOI summary CSV files.')
    args = parser.parse_args()

    args_eps_holder[0] = args.eps
    args_min_holder[0] = args.min_samples

    screen_w, screen_h, output_root = project_settings()
    fixations_path = find_fixations_csv(args.participant, output_root, args.fixations_csv)
    fixations_df = pd.read_csv(fixations_path)

    if 'PARTICIPANT_ID' in fixations_df.columns and args.participant is not None:
        pid_filter = f'{args.participant:02d}'
        pid_numeric = args.participant
        filtered = fixations_df[fixations_df['PARTICIPANT_ID'].astype(str).isin({pid_filter, str(pid_numeric)})].copy()
        if not filtered.empty:
            fixations_df = filtered

    labelled_fixations, aoi_summary = detect_aois_dbscan(
        fixations_df,
        eps_px=args.eps,
        min_samples=args.min_samples,
    )

    participant_label = 'all'
    if 'PARTICIPANT_ID' in labelled_fixations.columns and labelled_fixations['PARTICIPANT_ID'].notna().any():
        unique_pids = labelled_fixations['PARTICIPANT_ID'].astype(str).dropna().unique().tolist()
        if len(unique_pids) == 1:
            participant_label = unique_pids[0].zfill(2)
    elif args.participant is not None:
        participant_label = f'{args.participant:02d}'

    out_dir = Path(args.out_dir)
    if args.save_csv:
        save_outputs(labelled_fixations, aoi_summary, out_dir, stem=participant_label)

    trials = choose_trials(labelled_fixations, aoi_summary, args.trials, args.top_n)
    if not trials:
        print('No trials selected for visualization.')
        return

    print(f'Selected trials: {trials}')
    for trial in trials:
        plot_trial_aoi(
            labelled_fixations=labelled_fixations,
            aoi_summary=aoi_summary,
            participant_id=participant_label,
            trial=trial,
            width=screen_w,
            height=screen_h,
            images_dir=args.stimuli_dir,
            font_path=args.font_path,
            offset_x=args.offset_x,
            offset_y=args.offset_y,
            zoom_pad_x=args.zoom_pad_x,
            zoom_pad_y=args.zoom_pad_y,
            out_dir=out_dir,
        )


if __name__ == '__main__':
    main()
