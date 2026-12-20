"""v12 Figure 1 only: WTBD/WTBs2025 real imagery (CC BY 4.0) restored in manuscript; DTU panel (b) remains original schematic, no DTU pixels (CC BY-NC 3.0). Derived from make_figures_v10.py fig.1 section; footer spacing fixed."""
#!/usr/bin/env python3
"""v10 submission figures for NDT&E International (>=3740 px wide).

Redrawn from the original scripts/data, not upscaled from PNGs:
- Fig.1: based on make_fig_v8.py + cases/scan_results.json, except panel (b).
  The DTU real-imagery panel is REMOVED (DTU imagery is CC BY-NC 3.0) and
  replaced by an original schematic / box-scale drawing. No DTU pixels are
  loaded or reproduced. WTBD/WTBs2025 panels are CC BY 4.0 source imagery
  (native 1024/640 px) with vector boxes/text drawn at final resolution.
- Fig.2: heatmaps from make_figures.py data, labels updated to the v9
  Table 5 precision (0.0028 / 0.0055); binary panel is seed 0.
- Fig.3: recomputed from the test-split label files, as in make_fig_v8.py;
  annotation clipping at the right edge fixed.
- Fig.4: data from make_fig_v8.py / v9 Table 7; footer corrected to
  Table 7 and the conf.->0.01 recall updated to the full-split 0.005.

All figures: 7.48 in wide (190 mm, full text width) at 600 dpi = 4488 px.
Outputs: paper/submission-ndte/Figure_{1..4}_v10.png (originals untouched).
"""
import json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import numpy as np

BASE = pathlib.Path.home() / 'workspace/<PROJECT>'
OUT = BASE / 'paper/submission-ndte'
DPI = 600
BLUE, ORANGE, GREEN, VERM, PURP = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

R = json.load(open(BASE / 'paper/cases/scan_results.json'))
def find(k, img):
    return next(r for r in R[k] if r['image'] == img)

def show(ax, rec, gt=True, pred=False, zoom_gt=False, label_preds=True):
    im = np.asarray(Image.open(rec['path']).convert('RGB')); ax.imshow(im)
    W, H = rec['W'], rec['H']
    if gt:
        for g in rec['gt']:
            x1, y1, x2, y2 = g['xyxy']
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec='white', lw=3.0, clip_on=True))
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec=GREEN, lw=1.7, clip_on=True))
    if pred:
        for p in rec['pred']:
            x1, y1, x2, y2 = p['xyxy']
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec=VERM, lw=1.6, clip_on=True))
            if label_preds:
                short = {'coating_damage': 'coating', 'lightning_damage': 'lightning'}.get(p['name'], p['name'])
                lab = f"{short} {p['conf']:.2f}"
                tx = min(max(x1, 4), W - 0.40*W)
                if y1 < 12 and y2 > H - 46:      # full-height box: label inside, near top
                    ty, va = 30, 'top'
                elif y2 < H - 46:
                    ty, va = y2 + 6, 'top'
                else:
                    ty, va = max(y1 - 6, 26), 'bottom'
                ax.text(tx, ty, lab, fontsize=6.6, color='white', va=va, clip_on=True,
                        bbox=dict(fc=VERM, ec='none', pad=1.3))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#555555'); s.set_linewidth(0.9)
    if zoom_gt and rec['gt']:
        g = rec['gt'][0]['xyxy']; cx, cy = (g[0]+g[2])/2, (g[1]+g[3])/2
        half = max(W*0.09, (g[2]-g[0])*2)
        x0 = min(max(cx-half, 0), W-2*half); y0 = min(max(cy-half, 0), H-2*half)
        iax = ax.inset_axes([0.58, 0.04, 0.40, 0.40])
        iax.imshow(im[int(y0):int(y0+2*half), int(x0):int(x0+2*half)],
                   extent=(x0, x0+2*half, y0+2*half, y0))
        for gg in rec['gt']:
            iax.add_patch(Rectangle((gg['xyxy'][0], gg['xyxy'][1]),
                                    gg['xyxy'][2]-gg['xyxy'][0], gg['xyxy'][3]-gg['xyxy'][1],
                                    fill=False, ec=GREEN, lw=1.6))
        iax.set_xlim(x0, x0+2*half); iax.set_ylim(y0+2*half, y0)
        iax.set_xticks([]); iax.set_yticks([])
        for s in iax.spines.values():
            s.set_color(GREEN); s.set_linewidth(1.3)
        iax.text(.04, .96, 'zoom', transform=iax.transAxes, fontsize=7, color='white',
                 va='top', fontweight='bold', bbox=dict(fc=GREEN, ec='none', pad=1.4))

def dtu_schematic(ax):
    """Original schematic of the DTU tile regime + box scale. No DTU imagery.

    Frame = one 1024x1024 tile (100x100 units). The green square's area is
    exactly the DTU test-tile median relative box area, 0.466% of the frame
    (side = sqrt(0.00466)*100). The strip at the bottom shows the three
    domain medians as squares of exactly proportional area in the same units:
    WTBD 4.54%, DTU test 0.466%, WTBs2025 0.068% (test splits, Fig. 3).
    """
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#555555'); s.set_linewidth(0.9)
    ax.set_facecolor('#e8eef2')                                   # sky
    ax.add_patch(Polygon([(0, 0), (100, 0), (100, 34), (0, 52)],  # ground
                         closed=True, fc='#cfd8c2', ec='none', zorder=1))
    # diagonal blade band crossing the tile
    ax.add_patch(Polygon([(0, 58), (100, 84), (100, 100), (0, 76)],
                         closed=True, fc='#f7f9fa', ec='#9db2c0', lw=1.4, zorder=2))
    ax.plot([0, 100], [66, 91], color='#c3d0da', lw=1.0, zorder=3)
    ax.text(4, 95, 'blade (schematic)', fontsize=7.2, style='italic', color='#5a6d7a', zorder=4)
    # median box, drawn to scale, on the blade
    side = np.sqrt(0.466/100) * 100
    bx, by = 62 - side/2, 82 - side/2
    ax.add_patch(Rectangle((bx, by), side, side, fc=GREEN, ec='white', lw=1.2, alpha=0.95, zorder=5))
    ax.annotate('median box 0.466%\nof test tile (to scale)',
                xy=(bx, by), xytext=(6, 58), fontsize=7.4,
                fontweight='bold', color=GREEN, va='center', linespacing=1.3, clip_on=True,
                arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.2), zorder=6)
    # scale strip: three median squares, areas exactly proportional
    ax.add_patch(Rectangle((3, 13), 94, 33, fc='white', ec='#b9c6d2', lw=1.0, alpha=0.94, zorder=6))
    ax.text(50, 44.5, 'Median box area, same scale', ha='center', va='top',
            fontsize=7.4, fontweight='bold', color='#333333', zorder=7, clip_on=True)
    for cx, pct, lab, col in [(19, 4.54, 'WTBD\n4.54%', BLUE),
                              (50, 0.466, 'DTU\n0.466%', GREEN),
                              (81, 0.068, 'WTBs2025\n0.068%', ORANGE)]:
        s = np.sqrt(pct/100) * 100 * 0.55   # common display factor, areas stay proportional
        ax.add_patch(Rectangle((cx - s/2, 33 - s/2), s, s, fc=col, ec='white', lw=0.8, zorder=7))
        ax.text(cx, 24, lab, ha='center', va='top', fontsize=7.0, fontweight='bold',
                color=col, linespacing=1.25, zorder=7, clip_on=True)
    ax.text(50, 3, 'SCHEMATIC — no DTU image', ha='center', va='bottom',
            fontsize=7.6, fontweight='bold', color=VERM, clip_on=True,
            bbox=dict(fc='white', ec=VERM, pad=2.2), zorder=8)

# ---------------- Figure 1 ----------------
fig = plt.figure(figsize=(7.48, 6.45))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.25], left=.035, right=.985,
                      top=.86, bottom=.135, hspace=.78, wspace=.08)
ax = fig.add_subplot(gs[0, 0])
show(ax, find('WTBD->WTBD', 'WTBD__382.jpg'), gt=True)
ax.set_title('(a) WTBD — UAV, large boxes\nmedian box 4.54% of frame', fontsize=9.2, pad=5)
ax = fig.add_subplot(gs[0, 1]); dtu_schematic(ax)
ax.set_title('(b) DTU — intermediate (schematic)\nmedian box 0.466% of test tile', fontsize=9.0, pad=5)
ax = fig.add_subplot(gs[0, 2])
show(ax, find('WTBs2025->WTBs2025',
              'WTBs2025__erosion__2820_jpg.rf.1ef2860732792198ea7befb62117b7cc.jpg'),
     gt=True, zoom_gt=True)
ax.set_title('(c) WTBs2025 — far-shot, tiny boxes\nmedian box 0.068% of frame', fontsize=9.0, pad=5)
fig.text(.035, .985, '(a), (c)  Real imagery, ground-truth boxes (green);  (b)  schematic',
         fontsize=11, fontweight='bold', va='top')
cross = [
    ('(d) WTBD-trained → WTBs2025\noversized generic boxes; GT missed',
     find('WTBD->WTBs2025', 'WTBs2025__coating_detachment__6261_jpg.rf.b735a51b3aaba093e852ebc543cecff7.jpg'), True),
    ('(e) WTBs2025-trained → WTBD\nright place, wrong (generic) class',
     find('WTBs2025->WTBD', 'WTBD__1001.jpg'), False),
]
for j, (title, rec, zoom) in enumerate(cross):
    ax = fig.add_subplot(gs[1, j])
    show(ax, rec, gt=True, pred=True, zoom_gt=zoom)
    ax.set_title(title, fontsize=9.2, pad=5)
ax = fig.add_subplot(gs[1, 2]); ax.axis('off')
ax.text(0, 1, 'How to read (d)–(e)\n\nGreen = ground truth\nRed = cross-domain prediction\n(conf. ≥ 0.25)\n\n'
              '(d) Largest red box covers\n≈12.7% of the frame; the\nGT box is ≈0.004%.\n\n'
              '(e) Prediction overlaps GT\nbut is labelled\nlightning_damage (0.93)\nfor coating_damage.',
        fontsize=8.2, va='top', linespacing=1.45,
        bbox=dict(fc='#f4f6f8', ec='#b9c6d2', boxstyle='round,pad=0.45'))
fig.text(.035, .505, '(d)–(e)  Cross-domain predictions (qualitative)',
         fontsize=11, fontweight='bold', va='bottom')
fig.text(.5, .062,
         'WTBD (Ji et al. 2026), WTBs2025 (Zhang et al. 2026): CC BY 4.0.  Panel (b) is an original schematic;\n'
         'no DTU imagery is reproduced. DTU data: Shihavuddin & Chen, DOI 10.17632/hd96prn3nc, CC BY-NC 3.0;\n'
         'annotations Gohar et al. Examples chosen for visibility; medians: test splits (DTU all tiles 0.286%).',
         ha='center', va='top', fontsize=7.3, color='#444444')
fig.savefig(OUT / 'Figure_1_v12.png', dpi=DPI, facecolor='white'); plt.close(fig)
