"""Exact test bed: gaps to the grid upper bound on the optimal value, from the exact
evaluation. Usage: r1_figure_e1.py cells.csv out.pdf
(a) gap against the stocked rate after a sale, with bin means; (b) mean gap by network size.
IM* (isolated optimal stopping) is added to both panels."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})

c = pd.read_csv(sys.argv[1]); c = c[c.V_opt16001 > 0]
gap = lambda v: 100 * (c.V_opt16001 - v) / c.V_opt16001
G = {'IM': gap(c.V_im), 'IM*': gap(c.V_iso), 'PM': gap(c.V_pm), 'PMP': gap(c.V_pmp_grid)}
lab = {'IM': 'isolated myopic (IM)', 'IM*': 'isolated optimal (IM$^*$)', 'PM': 'pooled myopic (PM)', 'PMP': 'pooled myopic + probe (PMP)'}
col = {'IM': '#7f7f7f', 'IM*': '#b07aa1', 'PM': '#1f4e79', 'PMP': '#e07b00'}
mk = {'IM': 's', 'IM*': 'D', 'PM': 'o', 'PMP': '^'}
plt.rcParams.update({'font.size': 7, 'axes.facecolor': 'white', 'figure.facecolor': 'white'})
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.3))
edges = [0.75, 1.5, 3, 4.5, 6, 9]
x = c.stocked_rate.values
for p in ['IM', 'IM*', 'PM', 'PMP']:
    ax[0].scatter(x, G[p], s=3, color=col[p], alpha=0.25, linewidths=0)
    mids, means = [], []
    lo = np.r_[x.min() - 1e-9, edges]; hi = np.r_[edges, x.max() + 1e-9]
    for a, b in zip(lo, hi):
        sel = (x > a) & (x <= b)
        if sel.sum():
            mids.append(np.exp(np.log(x[sel]).mean())); means.append(G[p][sel].mean())
    ax[0].plot(mids, means, color=col[p], lw=1.2, label=lab[p])
ax[0].set_xscale('log'); ax[0].set_xlabel(r'stocked rate after a sale, $\Lambda^+$'); ax[0].set_ylabel('gap to upper bound (%)')
ax[0].set_title('(a) Gap by stocked rate', fontsize=7); ax[0].legend(frameon=False, fontsize=6)
Ns = sorted(c.N.unique())
for p in ['IM', 'IM*', 'PM', 'PMP']:
    ax[1].plot(Ns, [G[p][c.N == n].mean() for n in Ns], color=col[p], marker=mk[p], ms=3, lw=1.2)
ax[1].set_xlabel('number of stores $N$'); ax[1].set_ylabel('mean gap (%)'); ax[1].set_xticks(Ns)
ax[1].set_title('(b) Mean gap by network size', fontsize=7)
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2])
print({p: round(float(G[p].mean()), 2) for p in G})
