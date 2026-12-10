"""Figures from recorded results (E1 exact test bed) and exact belief recursions (M0)."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
                     'pdf.fonttype': 42})
C = {'PM': '#1f4e79', 'PMP': '#c55a11', 'IM': '#7f7f7f', 'OPT': '#000000'}
W = 6.3

def chain(lams, k=0.4, m=1.0, h=0.05):
    lams = np.asarray(lams, float); kap = k / (m * (1 - np.exp(-lams)))
    c = [1 - h]; rates = []
    while c[-1] > kap.min() and len(c) < 60:
        S = kap < c[-1]; L = lams[S].sum(); rates.append(L)
        e = np.exp(-L); c.append((1 - h) * c[-1] * e / (c[-1] * e + 1 - c[-1]))
    return np.array(c), kap

def fig1(out):
    k = 0.12
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
    ax = axes[0]
    for N, ls, mk in [(1, '-', 'o'), (3, '--', 's'), (8, ':', '^')]:
        c, kap = chain(np.full(N, 0.3), k=k)
        ax.plot(range(len(c)), c, ls, color=C['PM'], marker=mk, ms=3, lw=1, label=f'$N={N}$')
        ax.plot(len(c) - 1, c[-1], marker='*', ms=9, color=C['PMP'], zorder=5)
    kap1 = chain([0.3], k=k)[1][0]
    ax.axhline(kap1, color='0.4', lw=0.7)
    ax.text(0.1, kap1 * 0.86, r'stocking threshold $\kappa$', fontsize=7.5, color='0.3', va='top')
    ax.set_yscale('log'); ax.set_ylim(1e-2, 1.3)
    ax.set_xlabel('quiet periods since the last sale'); ax.set_ylabel(r'pooled belief $\pi$ (season on)')
    ax.legend(fontsize=7.5, loc='lower left'); ax.set_title(r'(a) Symmetric stores, $\lambda_i=0.3$', fontsize=8.5)
    ax = axes[1]
    lams = np.array([0.6, 0.45, 0.35, 0.3, 0.25])
    c, kap = chain(lams, k=k)
    for kk in sorted(kap):
        if kk < 1:
            ax.axhline(kk, color='0.65', lw=0.5, ls='--')
    ax.plot(range(len(c)), c, '-', color=C['PM'], marker='o', ms=3, lw=1, label='pooled network')
    ax.plot(len(c) - 1, c[-1], marker='*', ms=9, color=C['PMP'], zorder=5)
    c1, k1 = chain([0.6], k=k)
    ax.plot(range(len(c1)), c1, '-', color=C['IM'], marker='s', ms=3, lw=1, label='fastest store alone')
    ax.plot(len(c1) - 1, c1[-1], marker='*', ms=9, color=C['PMP'], zorder=5, label=r'abandonment belief $b^*$')
    ax.set_yscale('log'); ax.set_ylim(1e-2, 1.3)
    ax.set_xlabel('quiet periods since the last sale'); ax.legend(fontsize=7, loc='lower left')
    ax.set_title(r'(b) Heterogeneous stores (dashed: $\kappa_i$)', fontsize=8.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)

def fig2(csv, out):
    d = pd.read_csv(csv); d = d[d.V_opt > 1e-9].copy()
    for p in ['pm', 'pmp', 'im']:
        d['g_' + p] = 100 * (d.V_opt - d['V_' + p]) / d.V_opt
    bins = [0, 0.75, 1.5, 3, 4.5, 6, 9, 100]
    d['b'] = pd.cut(d.stocked_rate, bins)
    g = d.groupby('b', observed=True)[['g_pm', 'g_pmp', 'g_im', 'stocked_rate']].mean()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.4))
    ax = axes[0]
    for p, lab in [('im', 'isolated myopic (IM)'), ('pm', 'pooled myopic (PM)'), ('pmp', 'pooled myopic + probe (PMP)')]:
        ax.scatter(d.stocked_rate, d['g_' + p], s=5, alpha=0.25, color=C[p.upper()], lw=0)
        ax.plot(g.stocked_rate, g['g_' + p], '-', color=C[p.upper()], lw=1.3, label=lab)
    ax.set_xscale('log'); ax.set_xlabel(r'stocked rate after a sale, $\Lambda_{S(1-h)}$'); ax.set_ylabel('gap to Bayes-optimal (%)')
    ax.legend(fontsize=7, loc='upper right'); ax.set_title('(a) Gap by network stocked rate', fontsize=8.5)
    ax = axes[1]
    gn = d.groupby('N')[['g_pm', 'g_pmp', 'g_im']].mean()
    for p, mk in [('im', 's'), ('pm', 'o'), ('pmp', '^')]:
        ax.plot(gn.index, gn['g_' + p], '-', marker=mk, ms=3.5, color=C[p.upper()], lw=1.1)
    ax.set_xlabel('number of stores $N$'); ax.set_ylabel('mean gap (%)'); ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_title('(b) Mean gap by network size', fontsize=8.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)

if __name__ == '__main__':
    fig1(sys.argv[2]); fig2(sys.argv[1], sys.argv[3])
