"""Two figures: profit of calibrated perishable networks by network size, and the pooling contrast
on real demand with its minimum detectable effect (reads the output of r3_pooling_mde.py).

Usage (from the repository root): python code/r3_figures.py results/r3/pooling_mde.json figures
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight'})

N = [1, 2, 5, 10]
T = {'Correct prior': {'PM': [91.6, 86.7, 91.3, 92.7], 'IM': [91.6, 86.6, 90.6, 91.6], 'End-ignorant': [66.4, 67.1, 74.9, 80.9],
                       'TSB*': [80.4, 65.7, 69.1, 70.0], 'TSB-M*': [82.9, 81.3, 82.0, 82.1], 'Calendar*': [62.9, 57.1, 63.3, 62.8]},
     'End 21 days later': {'PM': [94.9, 95.1, 93.5, 94.4], 'IM': [94.9, 94.0, 91.7, 92.7], 'End-ignorant': [76.5, 77.8, 78.9, 84.9],
                           'TSB*': [66.6, 69.8, 67.4, 70.0], 'TSB-M*': [84.4, 84.0, 82.4, 80.1], 'Calendar*': [67.8, 68.8, 67.8, 65.1]},
     'Dispersed store rates': {'PM': [90.4, 90.6, 89.0, 90.1], 'IM': [90.4, 90.5, 88.7, 90.2], 'End-ignorant': [78.2, 78.7, 77.4, 81.9],
                               'TSB*': [49.3, 54.1, 56.0, 57.1], 'TSB-M*': [81.8, 81.2, 79.9, 79.8], 'Calendar*': [74.7, 73.3, 68.3, 68.2]}}
STY = {'PM': ('#FF6600', 'o', 1.8, 5), 'IM': ('#6A0DAD', 's', 1.4, 4), 'TSB-M*': ('#00A896', 'D', 1.2, 3),
       'TSB*': ('#0050E6', '^', 1.0, 3), 'End-ignorant': ('#333333', 'v', 1.0, 2), 'Calendar*': ('#8C8C8C', 'x', 1.0, 2)}


def fig_calib(outdir):
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.7), sharey=True, gridspec_kw=dict(wspace=0.08))
    x = np.arange(4)
    for i, (ax, (blk, d)) in enumerate(zip(axs, T.items())):
        for p, v in d.items():
            c, mk, lw, z = STY[p]
            ax.plot(x, v, color=c, marker=mk, lw=lw, ms=4, zorder=z, label=p)
        ax.set_xticks(x, [str(n) for n in N])
        ax.set_title(blk)
        ax.margins(x=0.08)
        ax.set_xlabel('Stores in network')
        ax.text(-0.10, 1.02, 'abc'[i], transform=ax.transAxes, fontweight='bold', fontsize=10, ha='right', va='bottom')
    axs[0].set_ylabel('Profit (% of clairvoyant)')
    axs[0].set_ylim(45, 100)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
    fig.savefig(f'{outdir}/calib_profit.pdf')
    plt.close(fig)


def fig_pool(mde_json, outdir):
    M = json.load(open(mde_json))
    rows = [('Simulation, 5 stores', 0.7, 0.1, 1.9, None, 'sim'), ('Simulation, 10 stores', 1.1, 0.5, 2.3, None, 'sim')]
    for key, lab in [('M5 weekly base', 'M5 weekly, carry-over'), ('M5 daily carry-over', 'M5 daily, carry-over'),
                     ('M5 daily perishable', 'M5 daily, perishable'), ('FRN 1 pack/day', 'FRN-LT, 1 pack/day'),
                     ('FRN 2 pack/day', 'FRN-LT, 2 packs/day'), ('FRN 4 pack/day', 'FRN-LT, 4 packs/day')]:
        r = M[key]
        rows.append((lab, r['est'], r['lo'], r['hi'], r['mde80'], 'real'))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    for yi, (lab, e, lo, hi, mde, kind) in zip(y, rows):
        col = '#FF6600' if kind == 'sim' else '#0050E6'
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, solid_capstyle='butt')
        ax.plot(e, yi, 'o', color=col, ms=5, mfc=col if kind == 'sim' else 'white', mew=1.4, zorder=3)
        if mde is not None:
            ax.plot([-mde, mde], [yi, yi], '|', color='#555555', ms=7, mew=1.2, zorder=2)
            ax.text(2.75, yi, f'{mde:.2f}', va='center', ha='right', fontsize=7)
    ax.text(2.75, len(rows) - 0.45, 'MDE', ha='right', va='bottom', fontsize=7, color='#555555')
    ax.axvline(0, color='#999999', lw=0.8, zorder=0)
    ax.axvline(1, color='#999999', lw=0.8, ls=':', zorder=0)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-2.1, 2.8)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel('PM minus IM (points of benchmark profit)')
    fig.savefig(f'{outdir}/pooling_contrast.pdf')
    plt.close(fig)


if __name__ == '__main__':
    fig_calib(sys.argv[2])
    fig_pool(sys.argv[1], sys.argv[2])
