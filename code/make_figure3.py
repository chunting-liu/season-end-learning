"""Three panels: (a) stocked rate Lambda+ of the M5 networks at weekly and daily granularity;
(b) daily replay: pooling gain PM - IM per item-season against Lambda+;
(c) calibrated daily perishable networks: profit by network size (calibrated and misspecified data)."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42})
C = {'PM': '#1f4e79', 'IM': '#7f7f7f', 'EI': '#6a9f3c', 'TSBT': '#8e6bb8', 'CALT': '#b0b0b0'}
LAB = {'PM': 'PM', 'IM': 'IM', 'EI': 'end-ignorant', 'TSBT': 'TSB (tuned)', 'CALT': 'calendar (tuned)'}
diag, lamdiff_p, lamdiff_c, f_cal, f_mis, out = sys.argv[1:7]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7))
d = pd.read_csv(diag)
ax = axes[0]
bins = np.logspace(-0.5, 2.7, 25)
for g, col in [('daily', '#c55a11'), ('weekly', '#1f4e79')]:
    ax.hist(d[d.gran == g].Lambda_plus, bins=bins, color=col, alpha=0.6, label=g)
ax.axvline(6, color='0.3', lw=0.7, ls='--')
ax.set_xscale('log'); ax.set_xlabel(r'stocked rate $\Lambda^+$'); ax.set_ylabel('item-seasons')
ax.legend(fontsize=7); ax.set_title('(a) M5 networks', fontsize=8.5)

ax = axes[1]
x = pd.read_csv(lamdiff_p)
ax.scatter(x.Lambda_plus, x.pm_minus_im, s=6, color='#1f4e79', alpha=0.45, lw=0)
edges = np.array([0, 3, 6, 10, 15, 25, 1e9])
for f, col, lab in [(lamdiff_p, '#1f4e79', 'perishable'), (lamdiff_c, '#c55a11', 'carry-over')]:
    xx = pd.read_csv(f); mids, means = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (xx.Lambda_plus > lo) & (xx.Lambda_plus <= hi)
        if m.sum() >= 5:
            mids.append(np.median(xx.Lambda_plus[m])); means.append(xx.pm_minus_im[m].mean())
    ax.plot(mids, means, '-o', color=col, ms=3, lw=1.2, label=lab + ' (bin mean)')
ax.axhline(0, color='0.3', lw=0.6); ax.axvline(6, color='0.3', lw=0.7, ls='--')
ax.set_xscale('log'); ax.set_xlabel(r'stocked rate $\Lambda^+$ (daily)'); ax.set_ylabel('PM $-$ IM (points)')
ax.set_ylim(np.quantile(x.pm_minus_im, 0.01) - 1, np.quantile(x.pm_minus_im, 0.99) + 1)
ax.legend(fontsize=7); ax.set_title('(b) Daily replay', fontsize=8.5)

ax = axes[2]
for f, ls, tag in [(f_cal, '-', 'calibrated'), (f_mis, ':', 'misspecified')]:
    e = pd.read_csv(f)
    res = {}
    for N, g in e.groupby('N'):
        P = g.pivot_table(index=['item', 'year', 'rep'], columns='policy', values='profit')
        res[N] = 100 * P.sum() / P['ORACLE'].sum()
    R = pd.DataFrame(res).T
    for pol in ['PM', 'IM', 'EI', 'TSBT', 'CALT']:
        ax.plot(R.index, R[pol], ls, marker='o', ms=2.5, lw=1.1, color=C[pol], label=LAB[pol] if tag == 'calibrated' else None)
ax.set_xscale('log'); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(['1', '2', '5', '10'])
ax.set_xlabel('number of stores $N$'); ax.set_ylabel('% of clairvoyant profit')
ax.set_title('(c) Daily perishable', fontsize=8.5)
h_, l_ = ax.get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.legend(h_, l_, loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.savefig(out); plt.close(fig)
