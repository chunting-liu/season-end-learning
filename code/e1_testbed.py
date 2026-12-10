"""E1: exact test bed in the base model M0 (known rates, absorbing end, perishable stock)."""
import itertools, json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, 'code')
from m0 import M0

out_csv, out_json = sys.argv[1], sys.argv[2]
rows = []
grid = list(itertools.product([1, 2, 3, 4, 6, 8], [0.5, 1.0, 2.0], ['homog', 'hetero'], [0.25, 0.40, 0.55], [0.03, 0.08]))
t_all = time.time()
for idx, (N, lbar, het, kr, h) in enumerate(grid):
    if het == 'homog' or N == 1:
        lams = np.full(N, lbar)
    else:
        lams = np.linspace(0.5 * lbar, 1.5 * lbar, N)
    M = M0(lams, m=1.0, k=kr, h=h, H=30)
    t0 = time.time(); M.solve_opt(); t_opt = time.time() - t0
    t0 = time.time(); M.solve_pm(); M.solve_pm(probe=True); t_pm = time.time() - t0
    v_opt, v_pm, v_pmp = M.value_at(M.opt_V), M.value_at(M.pm_V), M.value_at(M.pmp_V)
    v_or = M.oracle_value()
    seed = 1000 + idx
    v_im, ab_im = M.simulate('IM', reps=3000, seed=seed)
    _, ab_pm = M.simulate('PM', reps=3000, seed=seed)
    _, ab_pmp = M.simulate('PMP', reps=3000, seed=seed)
    _, ab_opt = M.simulate('OPT', reps=3000, seed=seed)
    stocked_rate = float(M.lams[M.kappa < 1 - h].sum())  # rate of stores PM stocks right after a sale
    rows.append(dict(N=N, lbar=lbar, het=het, k_over_m=kr, h=h, H=30, rates=';'.join(f'{x:.3f}' for x in lams),
                     stocked_rate=stocked_rate, kappa_min=float(M.kappa.min()),
                     V_opt=v_opt, V_pm=v_pm, V_pmp=v_pmp, V_im=v_im, V_oracle=v_or,
                     ab_pm=ab_pm, ab_pmp=ab_pmp, ab_im=ab_im, ab_opt=ab_opt,
                     sec_opt=t_opt, sec_pm=t_pm))
    if idx % 20 == 0:
        print(idx, len(grid), round(time.time() - t_all), flush=True)
df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)
prof = df[df.V_opt > 1e-9].copy()
prof['voe_pm'] = (prof.V_opt - prof.V_pm) / prof.V_opt
prof['voe_pmp'] = (prof.V_opt - prof.V_pmp) / prof.V_opt
prof['gap_im'] = (prof.V_opt - prof.V_im) / prof.V_opt
summary = dict(cells=len(df), profitable_cells=len(prof),
               mean_gap_pm=float(prof.voe_pm.mean()), mean_gap_pmp=float(prof.voe_pmp.mean()), mean_gap_im=float(prof.gap_im.mean()),
               share_pm_optimal=float((prof.voe_pm < 1e-6).mean()), share_pmp_within_1pct=float((prof.voe_pmp < 0.01).mean()),
               by_N={int(n): dict(gap_pm=float(g.voe_pm.mean()), gap_pmp=float(g.voe_pmp.mean()), gap_im=float(g.gap_im.mean()),
                                   ab_pm=float(g.ab_pm.mean()), ab_im=float(g.ab_im.mean()), ab_opt=float(g.ab_opt.mean())) for n, g in prof.groupby('N')},
               max_sec_opt=float(df.sec_opt.max()), total_sec=time.time() - t_all)
json.dump(summary, open(out_json, 'w'), indent=1)
print(json.dumps(summary, indent=1))
