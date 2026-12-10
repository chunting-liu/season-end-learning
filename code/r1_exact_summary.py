"""Summary of the exact base-model evaluation (results/r1/e1_exact_cells.csv).

OPT is bracketed: the 16001-point grid value is an upper bound (linear interpolation of a convex
value function lies above it), and the best exactly evaluated feasible policy (PM, IM or isolated
optimal stocking) is a lower bound. Gaps are reported against the upper bound, so they overstate
the true gaps by at most the bracket width, which is reported."""
import json
import sys

import numpy as np
import pandas as pd

D = pd.read_csv(sys.argv[1])
P = D[D.V_opt16001 > 1e-9].copy()
P['UB'] = P.V_opt16001
P['LB'] = P[['V_pm', 'V_im', 'V_iso']].max(1)
gap = lambda v: 100 * (P.UB - v) / P.UB
P['g_pm'], P['g_im'], P['g_iso'], P['g_pmp'] = gap(P.V_pm), gap(P.V_im), gap(P.V_iso), gap(P.V_pmp_grid)
P['bracket'] = 100 * (P.UB - P.LB) / P.UB
out = {}
out['n_cells'] = int(len(P))
out['grid_rel_change_4001_16001_max'] = float((100 * (P.V_opt4001 - P.V_opt16001).abs() / P.UB).max())
out['grid_rel_change_4001_16001_mean'] = float((100 * (P.V_opt4001 - P.V_opt16001).abs() / P.UB).mean())
one = P[P.N == 1]
out['N1_pm_minus_im_max_abs'] = float((one.V_pm - one.V_im).abs().max())
out['N1_ub_minus_exact_opt_rel_max'] = float((100 * (one.UB - one.V_iso) / one.UB).max())
out['N1_ub_minus_exact_opt_rel_mean'] = float((100 * (one.UB - one.V_iso) / one.UB).mean())
out['N1_pm_grid_vs_exact_rel_max'] = float((100 * (one.V_pm_grid - one.V_pm).abs() / one.UB).max())
out['pm_grid_vs_exact_rel_max_all'] = float((100 * (P.V_pm_grid - P.V_pm).abs() / P.UB).max())
out['im_mc_vs_exact_rel_mean_abs'] = float((100 * (P.V_im_mc - P.V_im).abs() / P.UB).mean())
for nm in ['pm', 'im', 'iso', 'pmp']:
    out[f'mean_gap_{nm}'] = float(P[f'g_{nm}'].mean())
    out[f'median_gap_{nm}'] = float(P[f'g_{nm}'].median())
    out[f'vw_gap_{nm}'] = float(100 * (P.UB - P[{'pm': 'V_pm', 'im': 'V_im', 'iso': 'V_iso', 'pmp': 'V_pmp_grid'}[nm]]).sum() / P.UB.sum())
for tol in (1e-4, 1e-2, 1e-1):
    out[f'share_pm_within_{tol}pct'] = float((P.g_pm <= tol).mean())
out['share_certified'] = float(P.cert_b.mean())
out['n_certified'] = int(P.cert_b.sum())
out['n_certified_nontrivial'] = int((P.cert_b & ~P.cert_trivial).sum())
out['certified_max_gap_pm'] = float(P[P.cert_b].g_pm.max()) if P.cert_b.any() else None
out['n_pm_within_0.01pct_not_certified'] = int(((P.g_pm <= 1e-2) & ~P.cert_b).sum())
multi = P[P.N > 1]
out['n_multi'] = int(len(multi))
out['n_im_beats_pm'] = int((multi.V_im > multi.V_pm + 1e-9).sum())
out['n_iso_beats_pm'] = int((multi.V_iso > multi.V_pm + 1e-9).sum())
out['max_im_over_pm_pct'] = float((100 * (multi.V_im - multi.V_pm) / multi.V_pm).max())
out['mean_bracket'] = float(P.bracket.mean()); out['max_bracket'] = float(P.bracket.max())
# reversal profile: where IM beats PM
rev = multi[multi.V_im > multi.V_pm + 1e-9]
out['reversal_cells'] = rev[['N', 'lbar', 'het', 'k_over_m', 'h', 'stocked_rate']].to_dict('records')
byN = []
for N, g in P.groupby('N'):
    byN.append(dict(N=int(N), cells=int(len(g)), pm=g.g_pm.mean(), pmp=g.g_pmp.mean(), im=g.g_im.mean(), iso=g.g_iso.mean(),
                    pm_near=100 * (g.g_pm <= 1e-2).mean(), cert=100 * g.cert_b.mean(),
                    pstop_pm=g.P_stop_pm.mean(), pstop_im=g.P_stop_im_mean.mean(),
                    pfa_pm=g.P_fa_pm.mean(), pfa_im=g.P_fa_im_mean.mean(),
                    im_beats=int((g.V_im > g.V_pm + 1e-9).sum()), t_opt=g.t_opt4001.mean(), t_cert=g.t_cert.mean()))
allrow = dict(N='All', cells=int(len(P)), pm=P.g_pm.mean(), pmp=P.g_pmp.mean(), im=P.g_im.mean(), iso=P.g_iso.mean(),
              pm_near=100 * (P.g_pm <= 1e-2).mean(), cert=100 * P.cert_b.mean(), pstop_pm=P.P_stop_pm.mean(),
              pstop_im=P.P_stop_im_mean.mean(), pfa_pm=P.P_fa_pm.mean(), pfa_im=P.P_fa_im_mean.mean(),
              im_beats=int((multi.V_im > multi.V_pm + 1e-9).sum()), t_opt=P.t_opt4001.mean(), t_cert=P.t_cert.mean())
byN.append(allrow)
out['byN'] = byN
# Lambda+ bins for the PM gap and for the PM-IM difference
P['pm_minus_im'] = 100 * (P.V_pm - P.V_im) / P.UB
bins = [(0, 3), (3, 6), (6, 1e9)]
out['bins'] = [dict(lo=lo, hi=hi, n=int(((P.stocked_rate > lo) & (P.stocked_rate <= hi)).sum()),
                    pm_gap=float(P[(P.stocked_rate > lo) & (P.stocked_rate <= hi)].g_pm.mean()),
                    pm_minus_im=float(P[(P.stocked_rate > lo) & (P.stocked_rate <= hi) & (P.N > 1)].pm_minus_im.mean()))
               for lo, hi in bins]
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float)
# LaTeX table
CAP = (r"Exact test bed by network size (164 profitable cells). Gaps in \% of an upper bound on the optimal value, the OPT recursion on a 16{,}001-point belief grid "
       r"with linear interpolation; PM, IM and IM$^*$ are evaluated exactly, PMP is the value of its restricted program on a 4{,}001-point grid. "
       r"``PM at bound'' is the share of cells in which the PM gap is at most 0.01\%; ``Certified'' the share passing both tests of Theorem~\ref{thm:certificate}; "
       r"$\Prob(\FA)=b^*\Prob(T\le H)$ is the exact probability that the network (PM) or a store (IM, mean over stores) stops stocking for good while the season is live; "
       r"``IM$>$PM'' is the number of cells in which isolated myopic stocking earns more than pooled myopic stocking.")
with open(sys.argv[3], 'w') as f:
    f.write('\\begin{table}[t!]\n\\centering\\small\n\\caption{' + CAP + '}\\label{tab:e1}\n')
    f.write('\\begin{tabularx}{\\textwidth}{@{}rrRRRRRRRRR@{}}\n\\toprule\n')
    f.write(r"& & \multicolumn{4}{c}{Gap to upper bound (\%)} & PM at & Certified & \multicolumn{2}{c}{$\Prob(\FA)$} & IM$>$PM\\" + '\n'
            + r"\cmidrule(lr){3-6}\cmidrule(lr){9-10}" + '\n'
            + r"$N$ & Cells & PM & PMP & IM & IM$^*$ & bound (\%) & (\%) & PM & IM & (cells)\\" + '\n\\midrule\n')
    fmt = lambda x: f"{x:.1f}".replace('-0.0', '0.0')
    for r in byN:
        if r['N'] == 'All':
            f.write('\\midrule\n')
        f.write(f"{r['N']} & {r['cells']} & {fmt(r['pm'])} & {fmt(r['pmp'])} & {fmt(r['im'])} & {fmt(r['iso'])} & {r['pm_near']:.0f} & {r['cert']:.0f} & "
                f"{r['pfa_pm']:.2f} & {r['pfa_im']:.2f} & {r['im_beats']}" + r"\\" + "\n")
    f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n')
print(json.dumps({k: v for k, v in out.items() if k not in ('byN', 'reversal_cells')}, indent=1, default=float))
