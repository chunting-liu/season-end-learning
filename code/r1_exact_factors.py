"""Factor effects of the exact test bed, from the exact cells, and the
horizon sweep (H in {15, 60}, N <= 4) re-evaluated exactly (PM and IM exact, OPT on 16001 points).
Usage: r1_exact_factors.py e1_exact_cells.csv e1_addon_horizon.csv out.json"""
import json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from r1_exact_m0 import eval_myopic, cell_lams  # noqa: E402
from m0 import M0  # noqa: E402

c = pd.read_csv(sys.argv[1]); c = c[c.V_opt16001 > 0].copy()
gap = lambda opt, v: 100 * (opt - v) / opt
for p, col in [('PM', 'V_pm'), ('PMP', 'V_pmp_grid'), ('IM', 'V_im'), ('IMs', 'V_iso')]:
    c[p] = gap(c.V_opt16001, c[col])
out = {}
for f in ['k_over_m', 'lbar', 'h', 'het']:
    out[f] = {str(k): {p: round(float(v), 1) for p, v in g[['PM', 'PMP', 'IM', 'IMs']].mean().items()} for k, g in c.groupby(f)}
hz = pd.read_csv(sys.argv[2])
rows = []
for _, r in hz.iterrows():
    lams = cell_lams(int(r.N), float(r.lbar), r.het)
    M = M0(lams, m=1.0, k=float(r.k_over_m), h=float(r.h), H=int(r.H), grid=16001); M.solve_opt(); vo = M.value_at(M.opt_V)
    if vo <= 0:
        continue
    vpm = eval_myopic(lams, 1.0, float(r.k_over_m), float(r.h), int(r.H))['V']
    vim = sum(eval_myopic([l], 1.0, float(r.k_over_m), float(r.h), int(r.H))['V'] for l in lams)
    rows.append(dict(H=int(r.H), N=int(r.N), PM=gap(vo, vpm), PMP=gap(vo, r.V_pmp), IM=gap(vo, vim)))
H = pd.DataFrame(rows)
base = c[c.N <= 4]
out['horizon'] = {'30': {p: round(float(base[p].mean()), 1) for p in ['PM', 'PMP', 'IM']} | {'n': int(len(base))}}
for k, g in H.groupby('H'):
    out['horizon'][str(k)] = {p: round(float(g[p].mean()), 1) for p in ['PM', 'PMP', 'IM']} | {'n': int(len(g))}
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out))
