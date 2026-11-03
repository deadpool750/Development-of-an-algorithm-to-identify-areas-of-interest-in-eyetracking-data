"""Geometric AOI reference audit for REAL I-DT fixations.

Run from repository root (put this file in tests/):
    python tests/validate_geometric_aoi.py --participants 1 3 --trials 57 58 83
    python tests/validate_geometric_aoi.py
    python tests/validate_geometric_aoi.py --group-sizes 1 2 3 --label-source auto

A Verdana 40 pt (assumed 96 DPI) centered text is reconstructed on a
1920 x 1200 canvas. Reference labels are fixed character-column intervals,
optionally grouping adjacent alphanumeric characters, with ONLY a vertical
margin (+/- Y tolerance) around the visible glyph bounding box. X coordinates
and all gaze coordinates stay unchanged.

The reference represents a user-defined GEOMETRIC PARTITION, not confirmed
actual visual attention or true ground-truth AOIs. Agreement (ARI, pairwise F1)
is only defined on the geometrically eligible fixations, with results reported
alongside changing coverage and eligibility counts. Each tested tolerance can
include a different set of fixation points.

No input or pipeline output files are modified.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import adjusted_rand_score

SCREEN_W, SCREEN_H = 1920, 1200
FONT_PT, FONT_DPI = 40, 96  # DPI is an assumption, not verified experimental metadata
BACKGROUND = (207, 207, 207)
METHODS = ('DBSCAN', 'Agglomerative', 'GMM')
METHOD_DIRS = {'DBSCAN': 'dbscan', 'Agglomerative': 'agglomerative', 'GMM': 'gmm'}
COLORS = {'DBSCAN': '#377fc0', 'Agglomerative': '#149c8d', 'GMM': '#dc8e38'}

# FIXED settings matching the previous full comparison; not claiming optimum.
PARAMS = {
    'DBSCAN': {'eps_px': 20.0, 'min_samples': 2},
    'Agglomerative': {'distance_threshold_px': 40.0, 'linkage': 'average', 'min_cluster_size': 2},
    'GMM': {'max_components': 6, 'covariance_type': 'diag', 'min_cluster_size': 2,
            'min_confidence': 0.0, 'reg_covar': 1.0, 'n_init': 3, 'random_state': 42},
}

@dataclass(frozen=True)
class Geometry:
    text: str
    bbox: tuple[int, int, int, int]
    char_edges: tuple[float, ...]
    char_group_ids: tuple[int, ...]
    n_groups: int


def find_verdana(explicit: str | None) -> tuple[Path, str]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f'Cannot find specified font: {path}')
        return path, f'Explicit font: {path.name} (check whether Verdana)'
    windir = Path(os.environ.get('WINDIR', 'C:/Windows'))
    path = windir / 'Fonts' / 'verdana.ttf'
    if path.is_file():
        return path, 'Windows Verdana'
    from matplotlib import font_manager
    try:
        path = Path(font_manager.findfont('Verdana', fallback_to_default=False))
        if path.is_file():
            return path, 'Verdana'
    except (ValueError, OSError):
        pass
    raise FileNotFoundError(
        'Verdana was not found. Install Verdana, or provide --font-path PATH_TO_TTF. '
        'The program will not silently replace the font.'
    )


def build_geometry_function(font: ImageFont.FreeTypeFont):
    @lru_cache(maxsize=512)
    def geometry(text: str, group_size: int) -> Geometry:
        if not text or not text.strip():
            raise ValueError('Missing stimulus string')
        box = font.getbbox(text)
        if box is None:
            raise ValueError(f'Cannot measure stimulus {text!r}')
        left, top, right, bottom = box
        w, h = right - left, bottom - top
        if w <= 0 or h <= 0:
            raise ValueError(f'Empty glyph bounds: {text!r}')
        mask = Image.new('L', (w, h), 0)
        ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
        ink = mask.getbbox()
        if ink is None:
            raise ValueError(f'No rendered ink in stimulus: {text!r}')
        ink_x0, ink_y0, ink_x1, ink_y1 = ink
        ink_w, ink_h = ink_x1 - ink_x0, ink_y1 - ink_y0
        x0 = (SCREEN_W - ink_w) // 2
        y0 = (SCREEN_H - ink_h) // 2
        bbox = (x0, y0, x0 + ink_w, y0 + ink_h)

        # Advance-width-derived character boundaries, aligned with the same
        # *visible ink* crop that centers the whole stimulus on the screen.
        # These are typographic bins, not exact outlines for each character.
        edges = [float(x0)]
        for i in range(1, len(text)):
            pen_x = font.getlength(text[:i]) - left - ink_x0
            edges.append(float(np.clip(x0 + pen_x, x0, x0 + ink_w)))
        edges.append(float(x0 + ink_w))
        edges = np.maximum.accumulate(np.asarray(edges, dtype=float))
        edges[-1] = float(x0 + ink_w)

        # Punctuation/spacing joins the preceding alphanumeric character group;
        # group size counts letters/digits, not quotation marks or spaces.
        ids = []
        char_index = 0
        for char in text:
            if char.isalnum():
                ids.append(char_index // group_size)
                char_index += 1
            else:
                ids.append(max(0, (char_index - 1) // group_size))
        n_groups = len(set(ids))
        return Geometry(text, bbox, tuple(map(float, edges)), tuple(ids), n_groups)
    return geometry


def make_background(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    box = font.getbbox(text)
    left, top, right, bottom = box
    mask = Image.new('L', (right - left, bottom - top), 0)
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    crop = mask.crop(mask.getbbox())
    bg = Image.new('RGB', (SCREEN_W, SCREEN_H), BACKGROUND)
    bg.paste((0, 0, 0), ((SCREEN_W - crop.width)//2, (SCREEN_H - crop.height)//2), crop)
    return bg


def reference_labels(x: np.ndarray, y: np.ndarray, g: Geometry, tolerance_y: float) -> np.ndarray:
    """-1 outside geometric ROI; consecutive 2-char blocks by default inside."""
    labels = np.full(len(x), -1, dtype=int)
    x0, y0, x1, y1 = g.bbox
    valid = (np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1)
             & (y >= y0 - tolerance_y) & (y <= y1 + tolerance_y))
    if not valid.any():
        return labels
    edges = np.asarray(g.char_edges, dtype=float)
    # rightmost boundary included; clamps to final character.
    bins = np.searchsorted(edges, x[valid], side='right') - 1
    bins = np.clip(bins, 0, len(g.char_group_ids)-1)
    labels[valid] = np.asarray(g.char_group_ids, dtype=int)[bins]
    return labels


def pairwise_f1(t: np.ndarray, p: np.ndarray) -> float:
    """Unassigned predictions (-1) do not contribute positive predicted pairs."""
    if len(t) < 2:
        return float('nan')
    def pairs(count):
        return int(np.sum(count * (count - 1) // 2))
    true_pair = pairs(np.unique(t, return_counts=True)[1])
    if true_pair == 0:
        return float('nan')
    pp = p[p >= 0]
    pred_pair = pairs(np.unique(pp, return_counts=True)[1]) if len(pp) else 0
    tp = 0
    if len(pp):
        co = pd.DataFrame({'t': t[p >= 0], 'p': pp}).groupby(['t','p']).size().to_numpy(dtype=int)
        tp = pairs(co)
    precision = tp / pred_pair if pred_pair else 0.0
    recall = tp / true_pair
    return float(2*precision*recall/(precision+recall)) if precision+recall > 0 else 0.0


def align_predicted(original: pd.DataFrame, saved: pd.DataFrame, where: Path) -> np.ndarray:
    required = {'TRIAL_INDEX','FIXATION_X','FIXATION_Y','AOI_ID'}
    if missing := required - set(saved.columns):
        raise ValueError(f'{where}: missing columns: {sorted(missing)}')
    if {'FIXATION_ID','TRIAL_INDEX'} <= set(original.columns) & set(saved.columns):
        keys = ['TRIAL_INDEX', 'FIXATION_ID']
        if original.duplicated(keys).any() or saved.duplicated(keys).any():
            raise ValueError(f'{where}: duplicate fixation identifier in participant/trial')
        joined = original[keys+['FIXATION_X','FIXATION_Y']].merge(
            saved[keys+['FIXATION_X','FIXATION_Y','AOI_ID']],
            on=keys, how='left', validate='one_to_one', sort=False,
            suffixes=('_src','_aoi'), indicator=True,
        )
        if not joined['_merge'].eq('both').all():
            raise ValueError(f'{where}: saved labels do not cover all original fixations')
    else:
        if len(saved) != len(original) or not np.array_equal(
            saved['TRIAL_INDEX'].to_numpy(), original['TRIAL_INDEX'].to_numpy()
        ):
            raise ValueError(f'{where}: row count/trial order mismatch and FIXATION_ID unavailable')
        joined = pd.DataFrame({
            'FIXATION_X_src':original['FIXATION_X'].to_numpy(),
            'FIXATION_Y_src':original['FIXATION_Y'].to_numpy(),
            'FIXATION_X_aoi':saved['FIXATION_X'].to_numpy(),
            'FIXATION_Y_aoi':saved['FIXATION_Y'].to_numpy(),
            'AOI_ID':saved['AOI_ID'].to_numpy(),
        })
    for axis in ('X','Y'):
        s = pd.to_numeric(joined[f'FIXATION_{axis}_src'], errors='coerce').to_numpy(dtype=float)
        a = pd.to_numeric(joined[f'FIXATION_{axis}_aoi'], errors='coerce').to_numpy(dtype=float)
        if not np.allclose(s,a,rtol=0,atol=0.002,equal_nan=True):
            raise ValueError(f'{where}: saved {axis} coordinates differ from original data')
    values = pd.to_numeric(joined['AOI_ID'], errors='raise').to_numpy(dtype=int)
    return values


def config_equal(actual: dict, expected: dict) -> bool:
    for k,v in expected.items():
        if k not in actual:
            return False
        if isinstance(v, float):
            try:
                if not math.isclose(float(actual[k]),v,rel_tol=1e-9,abs_tol=1e-8):
                    return False
            except (TypeError,ValueError):
                return False
        elif actual[k] != v:
            return False
    return True


def read_fixation_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'No fixation file: {path}')
    data = pd.read_csv(path, dtype={'TrialTextShown': 'string'}, low_memory=False)
    required = {'TRIAL_INDEX','FIXATION_X','FIXATION_Y','TrialTextShown'}
    if missing := required - set(data.columns):
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    data['TRIAL_INDEX'] = pd.to_numeric(data['TRIAL_INDEX'],errors='coerce')
    data['FIXATION_X'] = pd.to_numeric(data['FIXATION_X'],errors='coerce')
    data['FIXATION_Y'] = pd.to_numeric(data['FIXATION_Y'],errors='coerce')
    return data.reset_index(drop=True)


def calculate_labels(orig: pd.DataFrame, participant: str, args) -> tuple[dict[str,np.ndarray],dict[str,str]]:
    labels, sources = {}, {}
    for method in METHODS:
        path = args.input_dir / participant / 'aoi' / f'{METHOD_DIRS[method]}_fixations.csv'
        meta_path = args.input_dir / participant / 'aoi' / f'{METHOD_DIRS[method]}_metadata.json'
        cached_error = None
        if args.label_source != 'recompute':
            try:
                if not path.is_file() or not meta_path.is_file():
                    raise FileNotFoundError('missing saved AOI CSV/metadata')
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                if not config_equal(meta.get('parameters',{}), PARAMS[method]):
                    raise ValueError(f'saved AOI parameters differ: {meta.get("parameters")}')
                labels[method] = align_predicted(orig, pd.read_csv(path,low_memory=False),path)
                sources[method] = 'saved'
                continue
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                cached_error = exc
                if args.label_source == 'saved':
                    raise ValueError(f'{participant} {method}: cannot use cached labels: {exc}. '
                                     'Run again with --label-source auto or --label-source recompute.') from exc
        if args.label_source == 'auto':
            print(f'  {method}: re-computing because saved data are unavailable/incompatible ({cached_error})',flush=True)
        from src.aoi.runner import run_aoi_detection
        labelled, _ = run_aoi_detection(orig.copy(deep=True),method=METHOD_DIRS[method],**PARAMS[method])
        if len(labelled) != len(orig):
            raise ValueError(f'{participant} {method}: output length mismatch')
        labels[method] = labelled['AOI_ID'].to_numpy(dtype=int)
        sources[method] = 'recomputed'
    return labels,sources


def evaluate_trial(pid: str, trial: int, group_size: int, tol: int,
                   x: np.ndarray, y: np.ndarray, pred: dict[str,np.ndarray],
                   g: Geometry, min_eligible: int) -> tuple[dict,list[dict]]:
    truth = reference_labels(x,y,g,tol)
    valid_coord = np.isfinite(x)&np.isfinite(y)
    eligible = truth >= 0
    n_eligible = int(eligible.sum())
    n_valid = int(valid_coord.sum())
    n_ref_groups = len(set(truth[eligible])) if n_eligible else 0
    can_ari = n_eligible >= min_eligible and n_ref_groups >= 2
    geom = {
        'PARTICIPANT_ID':pid,'TRIAL_INDEX':trial,'STIMULUS':g.text,
        'GROUP_SIZE':group_size,'TOLERANCE_Y_PX':tol,
        'N_VALID_FIXATIONS':n_valid,'N_GEOMETRY_ELIGIBLE':n_eligible,
        'GEOMETRY_COVERAGE_PCT':100*n_eligible/n_valid if n_valid else np.nan,
        'N_REFERENCE_AOIS_TOTAL':g.n_groups,'N_REFERENCE_AOIS_OCCUPIED':n_ref_groups,
        'ELIGIBLE_FOR_ARI':can_ari,
        'TEXT_Y_MIN':g.bbox[1],'TEXT_Y_MAX':g.bbox[3],
        'MEDIAN_DY_FROM_CENTER':float(np.median(y[valid_coord])-(g.bbox[1]+g.bbox[3])/2)
        if n_valid else np.nan,
    }
    records=[]
    for method in METHODS:
        a = pred[method]
        selected = a[eligible]
        assigned = selected>=0
        n_assigned = int(assigned.sum())
        ari = (float(adjusted_rand_score(truth[eligible],selected)) if can_ari else np.nan)
        n_true_assigned_groups = len(np.unique(truth[eligible][assigned])) if n_assigned else 0
        ari_assigned = (float(adjusted_rand_score(truth[eligible][assigned],selected[assigned]))
                        if n_assigned>=min_eligible and n_true_assigned_groups>=2 else np.nan)
        f1 = pairwise_f1(truth[eligible],selected) if can_ari else np.nan
        records.append({
            **geom,'METHOD':method,
            'N_ALGORITHM_AOIS_TRIAL':int(len(set(a) - {-1})),
            'N_ALGORITHM_AOIS_INSIDE_REFERENCE':int(len(set(selected) - {-1})),
            'N_ASSIGNED_INSIDE_REFERENCE':n_assigned,
            'ASSIGNED_INSIDE_REFERENCE_PCT':100*n_assigned/n_eligible if n_eligible else np.nan,
            'ARI_ALL_INCLUDING_NOISE':ari,
            'ARI_ASSIGNED_ONLY':ari_assigned,
            'PAIRWISE_F1_INCLUDING_NOISE_REJECTION':f1,
        })
    return geom, records


def plot_overall(results: pd.DataFrame, geometry: pd.DataFrame, target: Path, main_group: int):
    ds = results.loc[results['GROUP_SIZE'].eq(main_group)]
    gs = geometry.loc[geometry['GROUP_SIZE'].eq(main_group)]
    tolerances = sorted(gs['TOLERANCE_Y_PX'].unique())
    fig,axes = plt.subplots(1,2,figsize=(14,5.2),layout='constrained')
    coverage = gs.groupby('TOLERANCE_Y_PX').agg(n=('N_GEOMETRY_ELIGIBLE','sum'),total=('N_VALID_FIXATIONS','sum'))
    axes[0].plot(tolerances,100*coverage['n']/coverage['total'],marker='o',color='#34495e',lw=2.6)
    axes[0].set(title='Fixations covered by geometric reference',xlabel='Added vertical tolerance on EACH side [px]',ylabel='Reference coverage of valid fixations [%]')
    axes[0].set_ylim(0,100)
    axes[0].grid(alpha=.18)
    # Mean participant ARI, not pooling 1000s trials as independent persons.
    for method in METHODS:
        d=ds[ds.METHOD.eq(method)].groupby(['PARTICIPANT_ID','TOLERANCE_Y_PX'])['ARI_ALL_INCLUDING_NOISE'].mean().reset_index()
        v=d.groupby('TOLERANCE_Y_PX')['ARI_ALL_INCLUDING_NOISE'].mean()
        axes[1].plot(v.index,v.values,marker='o',lw=2.4,label=method,color=COLORS[method])
    axes[1].set(title='Agreement with the geometric partition',xlabel='Added vertical tolerance on EACH side [px]',ylabel='Mean participant ARI on eligible trials')
    axes[1].set_ylim(-.1,1.05)
    axes[1].grid(alpha=.18)
    axes[1].legend(loc='best')
    fig.suptitle(f'Vertical tolerance sensitivity | geometry = {main_group} letter(s)/AOI',fontsize=15,fontweight='bold')
    fig.text(.5,.01,'The evaluated fixation subset changes with tolerance. ARI is undefined when <2 reference groups occur.',ha='center',fontsize=9)
    fig.savefig(target/'01_tolerance_overview.png',dpi=170,facecolor='white',bbox_inches='tight')
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(14,5.3),layout='constrained')
    for method in METHODS:
        d=ds[ds.METHOD.eq(method)]
        p=d.groupby(['PARTICIPANT_ID','TOLERANCE_Y_PX'])['PAIRWISE_F1_INCLUDING_NOISE_REJECTION'].mean().reset_index()
        v=p.groupby('TOLERANCE_Y_PX')['PAIRWISE_F1_INCLUDING_NOISE_REJECTION'].mean()
        axes[0].plot(v.index,v.values,marker='o',lw=2.5,label=method,color=COLORS[method])
        p2=d.groupby('TOLERANCE_Y_PX').agg(n=('N_ASSIGNED_INSIDE_REFERENCE','sum'),den=('N_GEOMETRY_ELIGIBLE','sum'))
        axes[1].plot(p2.index,100*p2.n/p2.den.replace(0,np.nan),marker='o',lw=2.5,label=method,color=COLORS[method])
    axes[0].set(title='Pairwise F1 vs reference',xlabel='Y tolerance [px]',ylabel='Mean participant pairwise F1',ylim=(-.1,1.05))
    axes[1].set(title='Assignment among geometrically eligible fixations',xlabel='Y tolerance [px]',ylabel='Assigned within ROI [%]',ylim=(0,105))
    for ax in axes:
        ax.grid(alpha=.18);ax.legend()
    fig.suptitle('Keep agreement and fixation retention separate',fontsize=15,fontweight='bold')
    fig.savefig(target/'02_agreement_and_assignment.png',dpi=170,facecolor='white')
    plt.close(fig)

    # Important context: N of evaluable participant/trial records by tolerance.
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
    ds0=ds[ds.METHOD.eq('DBSCAN')]
    totals=ds0.groupby('TOLERANCE_Y_PX').agg(ari_eligible=('ELIGIBLE_FOR_ARI','sum'),all_trials=('TRIAL_INDEX','size'))
    ax.bar([str(v) for v in totals.index],totals.ari_eligible,alpha=.82,color='#5e8796')
    ax.set(title='Number of trials with enough information to calculate ARI',xlabel='Vertical tolerance [px]',ylabel='Eligible participant × trial combinations')
    for i,n in enumerate(totals.ari_eligible):ax.text(i,n+max(1,totals.ari_eligible.max()*.008),f'{int(n)}',ha='center',fontsize=9)
    ax.set_ylim(0,max(1,totals.ari_eligible.max()*1.12))
    fig.savefig(target/'03_ari_eligible_trials.png',dpi=170,facecolor='white')
    plt.close(fig)


def plot_case(out: Path, pid: str, trial: int, g: Geometry, font: ImageFont.FreeTypeFont,
              xx:np.ndarray,yy:np.ndarray,pred:dict[str,np.ndarray], group_size:int,tol:int,
              metrics:pd.DataFrame):
    bg=make_background(g.text,font)
    labels=reference_labels(xx,yy,g,tol)
    fig, axes=plt.subplots(2,2,figsize=(15,9.2))
    fig.subplots_adjust(left=.065,right=.985,top=.875,bottom=.105,hspace=.43,wspace=.17)
    x0,y0,x1,y1=g.bbox
    good=np.isfinite(xx)&np.isfinite(yy)
    xlow=max(0,min([x0]+xx[good].tolist())-55) if good.any() else x0-60
    xhigh=min(SCREEN_W,max([x1]+xx[good].tolist())+55) if good.any() else x1+60
    ylow=max(0,min([y0-tol]+yy[good].tolist())-45) if good.any() else y0-tol-50
    yhigh=min(SCREEN_H,max([y1+tol]+yy[good].tolist())+45) if good.any() else y1+tol+50
    panels=[('Geometric reference (independent of gaze)',labels)]+[(m,pred[m]) for m in METHODS]
    cmap=plt.get_cmap('tab10')
    for ax,(label,group_labels) in zip(axes.flat,panels):
        ax.imshow(bg,extent=(0,SCREEN_W,SCREEN_H,0),origin='upper',zorder=0)
        for gid in range(g.n_groups):
            idx=np.where(np.asarray(g.char_group_ids)==gid)[0]
            if not len(idx):continue
            left=float(g.char_edges[idx.min()]);right=float(g.char_edges[idx.max()+1])
            ax.add_patch(Rectangle((left,y0-tol),max(1,right-left),y1-y0+2*tol,
                                   facecolor=cmap(gid%10),edgecolor=cmap(gid%10),
                                   linewidth=1,linestyle='--',alpha=.16,zorder=1))
        for gid in sorted(set(group_labels)-{-1}):
            mask=(group_labels==gid)&good
            ax.scatter(xx[mask],yy[mask],s=31,alpha=.88,facecolors=[cmap(int(gid)%10)],
                       edgecolors='white',linewidth=.5,zorder=3)
        noise=(group_labels==-1)&good
        if np.any(noise):
            ax.scatter(xx[noise],yy[noise],s=27,alpha=.7,color='#616161',marker='x',zorder=4)
        ax.axhline(y0,color='#b94040',linewidth=1.2,alpha=.7)
        ax.axhline(y1,color='#b94040',linewidth=1.2,alpha=.7)
        ax.set_xlim(xlow,xhigh);ax.set_ylim(yhigh,ylow);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('Screen X [px]');ax.set_ylabel('Screen Y [px]')
        if label in METHODS:
            match=metrics[metrics.METHOD.eq(label)]
            if not match.empty:
                row=match.iloc[0]
                score=row.ARI_ALL_INCLUDING_NOISE
                metric='ARI n/a' if pd.isna(score) else f'ARI {score:.2f}'
                label+=f' | {metric} | {int(row.N_ALGORITHM_AOIS_TRIAL)} detected AOIs'
        ax.set_title(label,fontweight='bold',fontsize=11)
    fig.suptitle(f'Participant {pid} · Trial {trial} · {g.text!r} · {group_size} characters/group · ±{tol} px Y\n'
                 f'{int(np.sum(labels>=0))}/{int(np.sum(good))} fixations in geometric reference',fontweight='bold',fontsize=15,y=.977)
    fig.text(.5,.042,'Colored rectangles = reconstructed geometric bins; dark x = outside ROI (reference) or algorithm noise (methods). '
                   'Geometry is not independently verified ground truth.',ha='center',fontsize=9)
    path=out/f'P{pid}_T{trial:02d}_Y{tol:02d}_G{group_size}.png'
    fig.savefig(path,dpi=160,facecolor='white',bbox_inches='tight');plt.close(fig)
    print(f'  Visualization saved: {path}',flush=True)


def make_report(summary: pd.DataFrame, args, font_desc: str, n_people:int, n_trials:int) -> str:
    main=summary[summary.GROUP_SIZE.eq(args.group_sizes[0])]
    lines=[
        '# Real eye-tracking: reconstructed geometric AOI audit', '',
        f'- Participants: **{n_people}**; participant/trials: **{n_trials}**.',
        f'- Font: **{font_desc}**, 40 pt, assumed 96 DPI, screen 1920 × 1200.',
        '- Stimulus center (960, 600), NO manual offset, original gaze coordinates unchanged.',
        f'- Geometric groups: **{args.group_sizes}** consecutive alphanumeric characters per AOI.',
        f'- Vertical tolerances ± **{args.tolerances} px**; no horizontal margin.',
        f'- Labels: `{args.label_source}` (saved labels used only if data and parameter metadata match).',
        '- Algorithm settings: DBSCAN eps20/min_samples2, Agglomerative average40/min_cluster_size2, GMM diag/BIC/max6.',
        '', '## Key outputs', '',
        '`summary_by_tolerance.csv` contains participant-macro ARI and pairwise F1, weighted geometric coverage,',
        'assignment share inside the geometric ROI, and numbers of valid trials for ARI.',
        '',
        '| Group size | Tolerance Y | Method | Geometric coverage (%) | Mean participant ARI | Pairwise F1 | Trials with ARI |',
        '|---:|---:|---|---:|---:|---:|---:|',
    ]
    for _,r in main.iterrows():
        lines.append(f"| {int(r.GROUP_SIZE)} | {int(r.TOLERANCE_Y_PX)} | {r.METHOD} | "
                     f"{r.GEOMETRY_COVERAGE_PCT:.1f} | {r.MEAN_PARTICIPANT_ARI:.3f} | "
                     f"{r.MEAN_PARTICIPANT_PAIR_F1:.3f} | {int(r.N_TRIALS_WITH_ARI)} |")
    lines += ['', '## How to interpret', '',
        '- This measures agreement with a PREDEFINED SPATIAL PARTITION of reconstructed text, not accuracy against known visual-attention ground truth.',
        '- The same real I-DT fixation coordinates are used for the three algorithms.',
        '- For a given tolerance, the geometric set of eligible fixations is identical for all three methods.',
        '- Increasing vertical tolerance CHANGES the tested fixation subset; an increased ARI is not by itself proof of better spatial accuracy.',
        '- ARI includes algorithm noise labelled -1 as a single predicted group. Use together with assignment coverage and pairwise F1.',
        '- Trials with fewer than two occupied geometric groups or too few eligible fixations have undefined ARI and are excluded from its average.',
        '- The geometric reference is controlled by arbitrary group size (1, 2, 3... characters). Report sensitivity rather than claiming one granularity is objective.',
        '- User-selected metrics cannot reveal the true areas of attention; eye tracking position uncertainty, typography and participant behavior remain limitations.',
        '- GMM limits detected components to six, so per-character ground truth is not balanced for longer stimuli. Group-size 2 is a pragmatic comparison, not ground truth.',
        '', '## Outputs', '',
        '- `per_trial_metrics.csv`: per participant, trial, method, group size and Y margin.',
        '- `geometry_per_trial.csv`: how many real fixations fall in the geometric reference.',
        '- `summary_by_participant.csv`: equal-weight trial summaries within each participant.',
        '- `summary_by_tolerance.csv`: equal-weight participant means, and pooled coverage.',
        '- `01_tolerance_overview.png`, `02_agreement_and_assignment.png`, `03_ari_eligible_trials.png`.',
        '- `examples/*.png`: four-panel geometric reference / three-algorithm comparisons.',
        '', '## No destructive changes', '',
        'Existing output/ data, I-DT CSV, EyeLink references and AOI method outputs were never edited.',
    ]
    return '\n'.join(lines)+'\n'


def main(argv=None):
    p=argparse.ArgumentParser(description='Compare 3 AOI methods to reconstructed text geometry with ONLY vertical tolerance.')
    p.add_argument('--input-dir',type=Path,default=Path('output'))
    p.add_argument('--out-dir',type=Path,default=Path('geometric_aoi_validation'))
    p.add_argument('--participants',nargs='+',type=int,default=None)
    p.add_argument('--trials',nargs='+',type=int,default=None)
    p.add_argument('--tolerances',nargs='+',type=int,default=[0,10,20,30,40,50])
    p.add_argument('--group-sizes',nargs='+',type=int,default=[2],help='Characters per geometric AOI; try 1 2 3 for sensitivity analysis.')
    p.add_argument('--label-source',choices=['auto','saved','recompute'],default='auto',help='auto uses matching saved files, otherwise recalculates labels')
    p.add_argument('--min-eligible',type=int,default=4)
    p.add_argument('--font-path',default=None,help='Explicit TTF; use Windows Verdana by default')
    p.add_argument('--plot-participants',nargs='+',type=int,default=[1,3])
    p.add_argument('--plot-trials',nargs='+',type=int,default=[1,57,58,83])
    p.add_argument('--plot-tolerance',type=int,default=30)
    p.add_argument('--max-plots',type=int,default=8)
    args=p.parse_args(argv)
    if not args.tolerances or any(v<0 or v>300 for v in args.tolerances):p.error('Tolerances must be 0..300 px.')
    if not args.group_sizes or any(v<1 for v in args.group_sizes):p.error('Group sizes must be positive.')
    if args.min_eligible<2 or args.max_plots<0:p.error('--min-eligible >= 2 and --max-plots >= 0 required')
    args.tolerances=sorted(set(args.tolerances));args.group_sizes=list(dict.fromkeys(args.group_sizes))
    path,font_desc=find_verdana(args.font_path)
    font=ImageFont.truetype(str(path),round(FONT_PT*FONT_DPI/72))
    geom_builder=build_geometry_function(font)
    files=sorted(args.input_dir.glob('[0-9][0-9]/[0-9][0-9]_fixations.csv'))
    files=[f for f in files if f.parent.name+'_fixations.csv'==f.name]
    if args.participants is not None:
        participants={f'{i:02d}' for i in args.participants}
        found={f.parent.name for f in files}
        if absent:=participants-found:
            p.error(f'No fixation files for participants: {sorted(absent)}')
        files=[f for f in files if f.parent.name in participants]
    if not files:p.error(f'No output/XX/XX_fixations.csv files found in {args.input_dir}')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    examples=args.out_dir/'examples';examples.mkdir(exist_ok=True)
    geom_rows,metric_rows=[],[];plot_rows=[];origins={};provenance=[]
    print(f'Geometric validation | files={len(files)}, font={font_desc}, Y tolerances={args.tolerances}',flush=True)
    for filename in files:
        pid=filename.parent.name
        original=read_fixation_file(filename)
        if args.trials is not None:
            original=original.loc[original.TRIAL_INDEX.isin(args.trials)].copy().reset_index(drop=True)
        if original.empty:
            continue
        pred,src=calculate_labels(original,pid,args)
        provenance.append({'PARTICIPANT_ID':pid,**src})
        n_trial=0
        for value,frame in original.groupby('TRIAL_INDEX',sort=True):
            if not np.isfinite(value) or value!=int(value):continue
            trial=int(value)
            idx=frame.index.to_numpy(dtype=int)
            possible=frame['TrialTextShown'].dropna().astype(str).str.strip()
            possible=possible[possible!='']
            if possible.empty:
                print(f'Warning: {pid}, trial {trial}: missing stimulus; skipped',flush=True)
                continue
            if possible.nunique()!=1:
                raise ValueError(f'{pid}/{trial}: inconsistent stimulus texts: {possible.unique().tolist()}')
            text=possible.iloc[0]
            xx=frame.FIXATION_X.to_numpy(dtype=float);yy=frame.FIXATION_Y.to_numpy(dtype=float)
            labels={method:pred[method][idx] for method in METHODS}
            for group_size in args.group_sizes:
                g=geom_builder(text,group_size)
                for tol in args.tolerances:
                    geom, rec=evaluate_trial(pid,trial,group_size,tol,xx,yy,labels,g,args.min_eligible)
                    geom_rows.append(geom);metric_rows.extend(rec)
                    if (pid in {f'{i:02d}' for i in args.plot_participants} and
                        trial in args.plot_trials and tol==args.plot_tolerance and
                        group_size==args.group_sizes[0] and len(plot_rows)<args.max_plots):
                        plot_rows.append((pid,trial,g,xx.copy(),yy.copy(),{m:a.copy() for m,a in labels.items()},
                                          group_size,tol,pd.DataFrame(rec)))
            n_trial+=1
        print(f'Participant {pid}: {n_trial} trials | label source: {src}',flush=True)
    if not metric_rows:
        p.error('No trials with readable stimulus text were found')
    d=pd.DataFrame(metric_rows);geom=pd.DataFrame(geom_rows)
    d.to_csv(args.out_dir/'per_trial_metrics.csv',index=False,float_format='%.5f')
    geom.to_csv(args.out_dir/'geometry_per_trial.csv',index=False,float_format='%.5f')

    by_person=d.groupby(['PARTICIPANT_ID','GROUP_SIZE','TOLERANCE_Y_PX','METHOD'],sort=False).agg(
        N_TRIALS=('TRIAL_INDEX','count'),N_TRIALS_WITH_ARI=('ARI_ALL_INCLUDING_NOISE','count'),
        MEAN_ARI=('ARI_ALL_INCLUDING_NOISE','mean'),MEDIAN_ARI=('ARI_ALL_INCLUDING_NOISE','median'),
        MEAN_PAIR_F1=('PAIRWISE_F1_INCLUDING_NOISE_REJECTION','mean'),
        MEAN_ARI_ASSIGNED_ONLY=('ARI_ASSIGNED_ONLY','mean'),
    ).reset_index()
    by_person.to_csv(args.out_dir/'summary_by_participant.csv',index=False,float_format='%.5f')
    aggregated=d.groupby(['GROUP_SIZE','TOLERANCE_Y_PX','METHOD'],sort=False).agg(
        N_TRIALS=('TRIAL_INDEX','size'),N_TRIALS_WITH_ARI=('ARI_ALL_INCLUDING_NOISE','count'),
        N_GEOMETRY_ELIGIBLE_TOTAL=('N_GEOMETRY_ELIGIBLE','sum'),
        N_VALID_FIXATIONS_TOTAL=('N_VALID_FIXATIONS','sum'),
        N_ASSIGNED_INSIDE_REFERENCE_TOTAL=('N_ASSIGNED_INSIDE_REFERENCE','sum'),
    ).reset_index()
    persons=by_person.groupby(['GROUP_SIZE','TOLERANCE_Y_PX','METHOD'],sort=False).agg(
        N_PARTICIPANTS=('PARTICIPANT_ID','nunique'),
        MEAN_PARTICIPANT_ARI=('MEAN_ARI','mean'),
        MEAN_PARTICIPANT_PAIR_F1=('MEAN_PAIR_F1','mean'),
        MEAN_PARTICIPANT_ARI_ASSIGNED_ONLY=('MEAN_ARI_ASSIGNED_ONLY','mean'),
    ).reset_index()
    agg=aggregated.merge(persons,on=['GROUP_SIZE','TOLERANCE_Y_PX','METHOD'],validate='one_to_one')
    agg['GEOMETRY_COVERAGE_PCT']=100*agg.N_GEOMETRY_ELIGIBLE_TOTAL/agg.N_VALID_FIXATIONS_TOTAL.replace(0,np.nan)
    agg['ASSIGNED_INSIDE_REFERENCE_PCT']=100*agg.N_ASSIGNED_INSIDE_REFERENCE_TOTAL/agg.N_GEOMETRY_ELIGIBLE_TOTAL.replace(0,np.nan)
    agg.sort_values(['GROUP_SIZE','TOLERANCE_Y_PX','METHOD']).to_csv(args.out_dir/'summary_by_tolerance.csv',index=False,float_format='%.5f')
    pd.DataFrame(provenance).to_csv(args.out_dir/'label_provenance.csv',index=False)
    plot_overall(d,geom,args.out_dir,args.group_sizes[0])
    for pid,trial,g,xx,yy,labels,group_size,tol,rec in plot_rows:
        plot_case(examples,pid,trial,g,font,xx,yy,labels,group_size,tol,rec)
    n_trials=int(geom.loc[geom.GROUP_SIZE.eq(args.group_sizes[0])&geom.TOLERANCE_Y_PX.eq(args.tolerances[0])].shape[0])
    (args.out_dir/'REPORT.md').write_text(make_report(agg,args,font_desc,len(files),n_trials),encoding='utf-8')
    (args.out_dir/'metadata.json').write_text(json.dumps({
        'font':str(path),'font_description':font_desc,'screen':[SCREEN_W,SCREEN_H],
        'font_pt':FONT_PT,'assumed_dpi':FONT_DPI,
        'group_sizes':args.group_sizes,'y_tolerances':args.tolerances,
        'label_source':args.label_source,'algorithm_parameters':PARAMS,
        'number_of_participant_trial_pairs':n_trials,
        'geometry_definition':'Vertically expanded pixel-ink bbox; character pen-advance x boundaries; no X margin',
        'interpretation':'Geometry-based partition agreement, NOT independently validated ground truth',
    },indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSummary for primary group size:',args.group_sizes[0]);print(agg.loc[agg.GROUP_SIZE.eq(args.group_sizes[0]),[
        'TOLERANCE_Y_PX','METHOD','GEOMETRY_COVERAGE_PCT','MEAN_PARTICIPANT_ARI','N_TRIALS_WITH_ARI'
    ]].to_string(index=False,float_format=lambda v:f'{v:.3f}'))
    print(f'\nSaved reports and figures in: {args.out_dir.resolve()}',flush=True)


if __name__=='__main__':
    main()
