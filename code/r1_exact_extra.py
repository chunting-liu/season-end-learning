"""Further statistics of the exact test bed (against the upper bound)."""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
D = pd.read_csv(sys.argv[1]); P = D[D.V_opt16001 > 1e-9].copy(); UB = P.V_opt16001
g = lambda v: 100 * (UB - v) / UB
P['g_pm'], P['g_pmp'] = g(P.V_pm), g(P.V_pmp_grid)
hi = P[P.stocked_rate > 6]
out = dict(pmp_opt_share=float((P.g_pmp <= 1e-4).mean()), pmp_within1_share=float((P.g_pmp <= 1).mean()),
           pmp_max_gap=float(P.g_pmp.max()), pmp_max_cell=P.loc[P.g_pmp.idxmax(), ['N', 'lbar', 'het', 'k_over_m', 'h', 'stocked_rate']].to_dict(),
           rho_pm_lambda=float(spearmanr(P.g_pm, P.stocked_rate).correlation), rho_pm_N=float(spearmanr(P.g_pm, P.N).correlation),
           hi_n=int(len(hi)), hi_pm_opt_share=float((hi.g_pm <= 1e-4).mean()), hi_pm_mean_gap=float(hi.g_pm.mean()), hi_pm_max_gap=float(hi.g_pm.max()),
           hi_im_mean_gap=float(g(hi.V_im).mean()), iso_N2=float(g(P[P.N == 2].V_iso).mean()), iso_N8=float(g(P[P.N == 8].V_iso).mean()),
           opt_time_N8_mean=float(P[P.N == 8].t_opt4001.mean()), opt_time_N8_max=float(P[P.N == 8].t_opt4001.max()),
           cert_time_max=float(P.t_cert.max()), mc_im_se_mean=float((100 * P.V_im_mc_se / UB).mean()),
           mc_im_abs_err_mean=float((100 * (P.V_im_mc - P.V_im).abs() / UB).mean()))
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
