"""Exact test bed, an isolated store that runs its own single-store optimal policy
(IM-OPT), and robust summaries of the gaps (median and value-weighted means).
Each store i solves the single-store dynamic program of the base model with its own rate and
then acts on its own belief, updated from its own sales only."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'code')
from m0 import M0, ZMAX

cells_csv, out_csv, out_json = sys.argv[1:4]
REPS = 3000
d = pd.read_csv(cells_csv)
d = d[d.V_opt > 1e-9].reset_index(drop=True)
rows = []
for idx, r in d.iterrows():
    lams = np.array([float(x) for x in str(r.rates).split(';')])
    N, h, k, H = len(lams), r.h, r.k_over_m, int(r.H)
    pol = []
    for l in lams:
        S = M0([l], m=1.0, k=k, h=h, H=H); S.solve_opt()
        y = 1 + int(np.argmax((S.P[-1] * 1.0 * S.Emin[0] - k * np.arange(ZMAX))[1:]))
        pol.append((S, y))
    rng = np.random.default_rng(11000 + idx); tot = np.zeros(REPS)
    for rep in range(REPS):
        alive = True; pis = np.ones(N); prof = 0.0
        for t in range(1, H + 1):
            ys = np.zeros(N, int)
            for i, (S, _) in enumerate(pol):
                gi = int(round(pis[i] * (S.G - 1)))
                if S.subsets[S.opt_pol[t - 1][gi]]:
                    ys[i] = 1 + int(np.argmax((pis[i] * S.Emin[0] - k * np.arange(ZMAX))[1:]))
            D = rng.poisson(lams) if alive else np.zeros(N, int)
            z = np.minimum(D, ys); prof += z.sum() - k * ys.sum()
            for i in range(N):
                if z[i] > 0:
                    pis[i] = 1 - h
                elif ys[i] > 0:
                    e = np.exp(-lams[i]); pis[i] = (1 - h) * pis[i] * e / (pis[i] * e + 1 - pis[i])
                else:
                    pis[i] = (1 - h) * pis[i]
            if alive and rng.random() < h:
                alive = False
        tot[rep] = prof
    rows.append(dict(r.to_dict(), V_imopt=tot.mean(), V_imopt_se=tot.std(ddof=1) / np.sqrt(REPS)))
    if idx % 20 == 0:
        print(idx, len(d), flush=True)
A = pd.DataFrame(rows); A.to_csv(out_csv, index=False)
g = lambda v: 100 * (A.V_opt - v) / A.V_opt
res = {}
for name, v in [('pm', A.V_pm), ('pmp', A.V_pmp), ('im', A.V_im), ('imopt', A.V_imopt)]:
    x = g(v)
    res[name] = dict(mean=float(x.mean()), median=float(x.median()),
                     value_weighted=float(100 * (A.V_opt - v).sum() / A.V_opt.sum()), max=float(x.max()))
res['by_N_imopt'] = {int(n): float(g(gg.V_imopt).loc[gg.index].mean()) for n, gg in A.groupby('N')}
json.dump(res, open(out_json, 'w'), indent=1); print(json.dumps(res, indent=1))
