"""Generate Methods figures using the evaluation geometry, without gaze shifts."""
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
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for ext in ('pdf', 'png'):
            target = args.output / f'{stem}.{ext}'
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
    (args.output/'methods_geometry_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Geometric coverage: {sum(labels0>=0)}/{len(points)} -> {sum(labels1>=0)}/{len(points)}')
    if np.array_equal(labels0>=0, labels1>=0):
        print('NOTE: tolerance does not change eligibility in this trial. Choose another --method-trial if needed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--participant', type=int, default=1)
    parser.add_argument('--input', type=Path, help='Raw samples used only if stimulus text is missing from fixations.')
    parser.add_argument('--fixations', type=Path)
    parser.add_argument('--method-trial', '--trial', dest='method_trial', type=int, default=1)
    parser.add_argument('--font-path')
    parser.add_argument('--zoom-padding', type=float, default=25)
    parser.add_argument('--vertical-tolerance', type=float, default=30)
    parser.add_argument('--figure', choices=['all', 'pipeline', 'geometry'], default='all')
    parser.add_argument('--output', type=Path, default=ROOT/'figures'/'methods')
    args = parser.parse_args()
    if args.participant < 1 or args.method_trial < 1:
        parser.error('Participant and trial identifiers must be positive.')
    if any(not np.isfinite(v) or v <= 0 for v in [args.zoom_padding, args.vertical_tolerance]):
        parser.error('Zoom padding and vertical tolerance must be finite and positive.')
    try:
        configure_style()
        if args.figure in ('all', 'geometry'):
            generate_geometry_figures(None, args)
        if args.figure in ('all', 'pipeline'):
            generate_pipeline_figure(None, args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Error: {exc}\n')

if __name__ == '__main__':
    main()
