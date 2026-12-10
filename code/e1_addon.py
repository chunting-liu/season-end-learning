"""E1 add-on: distinct cells, per-store live abandonment, Monte Carlo errors, horizon sensitivity.

Part A (H = 30, the 198 distinct cells of the E1 grid): re-simulates PM and IM with
per-store counters (share of live store-periods left unstocked, and probability that a
given store is unstocked in some live period), and the standard error of the IM value.
OPT/PM/PMP values are taken from the E1 results file (same cells, same code).
Part B (H in {15, 60}, cells with N <= 4): full re-solve of OPT, PM, PMP and IM.
"""
import itertools, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'code')
from m0 import M0

e1_csv, out_csv, out_h_csv, out_json = sys.argv[1:5]
REPS = 3000


def sim_detail(M, policy, reps, seed):
    rng = np.random.default_rng(seed)
    N, H, h = M.N, M.H, M.h
    lams = M.lams
    prof = np.zeros(reps); live_sp = 0; unst_sp = 0
    store_ab = np.zeros(N); net_ab = 0
    for r in range(reps):
        alive = True; pi = 1.0; pis = np.ones(N)
        ever = np.zeros(N, bool); net = False; p = 0.0
        for t in range(1, H + 1):
            if policy == 'PM':
                ys = M.ym[:, int(round(pi * (M.G - 1)))].copy()
            else:
                ys = np.array([M.ym[i, int(round(pis[i] * (M.G - 1)))] for i in range(N)])
            D = rng.poisson(lams) if alive else np.zeros(N, int)
            z = np.minimum(D, ys)
            p += M.m * z.sum() - M.k * ys.sum()
            st = ys > 0
            if alive:
                live_sp += N; unst_sp += int((~st).sum())
                ever |= ~st
                net |= not st.any()
            if (z > 0).any():
                pi = 1 - h
            elif st.any():
                e = np.exp(-lams[st].sum()); pi = (1 - h) * pi * e / (pi * e + 1 - pi)
            else:
                pi = (1 - h) * pi
            for i in range(N):
                if z[i] > 0:
                    pis[i] = 1 - h
                elif st[i]:
                    e = np.exp(-lams[i]); pis[i] = (1 - h) * pis[i] * e / (pis[i] * e + 1 - pis[i])
                else:
                    pis[i] = (1 - h) * pis[i]
            if alive and rng.random() < h:
                alive = False
        prof[r] = p; store_ab += ever; net_ab += net
    return dict(value=prof.mean(), se=prof.std(ddof=1) / np.sqrt(reps),
                unstocked_live_share=unst_sp / max(live_sp, 1),
                store_abandon=float(store_ab.mean() / reps), network_abandon=net_ab / reps)


def cell_lams(N, lbar, het):
    return np.full(N, lbar) if (het == 'homog' or N == 1) else np.linspace(0.5 * lbar, 1.5 * lbar, N)


e1 = pd.read_csv(e1_csv)
e1 = e1[~((e1.N == 1) & (e1.het == 'hetero'))].reset_index(drop=True)   # duplicates of homog N=1
rows = []
for idx, r in e1.iterrows():
    lams = cell_lams(int(r.N), r.lbar, r.het)
    M = M0(lams, m=1.0, k=r.k_over_m, h=r.h, H=30)
    seed = 5000 + idx
    im = sim_detail(M, 'IM', REPS, seed); pm = sim_detail(M, 'PM', REPS, seed)
    rows.append(dict(r.to_dict(), V_im_se=im['se'], V_im2=im['value'], V_pm_mc=pm['value'], V_pm_mc_se=pm['se'],
                     unst_im=im['unstocked_live_share'], unst_pm=pm['unstocked_live_share'],
                     storeab_im=im['store_abandon'], storeab_pm=pm['store_abandon'],
                     netab_im=im['network_abandon'], netab_pm=pm['network_abandon']))
    if idx % 20 == 0:
        print('A', idx, len(e1), flush=True)
A = pd.DataFrame(rows)
A.to_csv(out_csv, index=False)

hrows = []
grid = [g for g in itertools.product([1, 2, 3, 4], [0.5, 1.0, 2.0], ['homog', 'hetero'], [0.25, 0.40, 0.55], [0.03, 0.08])
        if not (g[0] == 1 and g[2] == 'hetero')]
for H in (15, 60):
    for idx, (N, lbar, het, kr, h) in enumerate(grid):
        M = M0(cell_lams(N, lbar, het), m=1.0, k=kr, h=h, H=H)
        M.solve_opt(); M.solve_pm(); M.solve_pm(probe=True)
        im = sim_detail(M, 'IM', REPS, 9000 + idx)
        hrows.append(dict(H=H, N=N, lbar=lbar, het=het, k_over_m=kr, h=h, kappa_min=float(M.kappa.min()),
                          stocked_rate=float(M.lams[M.kappa < 1 - h].sum()),
                          V_opt=M.value_at(M.opt_V), V_pm=M.value_at(M.pm_V), V_pmp=M.value_at(M.pmp_V),
                          V_im=im['value'], V_im_se=im['se']))
    print('B', H, flush=True)
B = pd.DataFrame(hrows)
B.to_csv(out_h_csv, index=False)


def gaps(df):
    p = df[df.V_opt > 1e-9]
    g = lambda v: ((p.V_opt - v) / p.V_opt)
    return dict(cells=len(df), profitable=len(p), gap_pm=float(g(p.V_pm).mean()), gap_pmp=float(g(p.V_pmp).mean()),
                gap_im=float(g(p.V_im).mean()), share_pm_opt=float((g(p.V_pm) < 1e-6).mean()),
                share_pmp_1pct=float((g(p.V_pmp) < 0.01).mean()))


P = A[A.V_opt > 1e-9].copy()
P['gap_pm'] = (P.V_opt - P.V_pm) / P.V_opt
P['gap_im'] = (P.V_opt - P.V_im) / P.V_opt
P['gap_im_se'] = P.V_im_se / P.V_opt
trivial = P.kappa_min >= 1 - P.h
summary = dict(
    distinct=gaps(A),
    trivial_cells=int(trivial.sum()),
    nontrivial=dict(cells=int((~trivial).sum()), gap_pm=float(P.gap_pm[~trivial].mean()),
                    share_pm_opt=float((P.gap_pm[~trivial] < 1e-6).mean()),
                    share_pm_opt_lam6=float((P.gap_pm[(~trivial) & (P.stocked_rate > 6)] < 1e-6).mean()),
                    n_lam6=int(((~trivial) & (P.stocked_rate > 6)).sum())),
    gap_im_se_max=float(P.gap_im_se.max()), gap_im_se_mean=float(P.gap_im_se.mean()),
    by_N={int(n): dict(cells=len(g), gap_pm=float(g.gap_pm.mean()), gap_im=float(g.gap_im.mean()),
                       unst_pm=float(g.unst_pm.mean()), unst_im=float(g.unst_im.mean()),
                       storeab_pm=float(g.storeab_pm.mean()), storeab_im=float(g.storeab_im.mean()),
                       netab_pm=float(g.netab_pm.mean()), netab_im=float(g.netab_im.mean()))
          for n, g in P.groupby('N')},
    all_unst=dict(pm=float(P.unst_pm.mean()), im=float(P.unst_im.mean()),
                  storeab_pm=float(P.storeab_pm.mean()), storeab_im=float(P.storeab_im.mean())),
    horizon={int(H): gaps(g) for H, g in B.groupby('H')},
    horizon_H30_same_cells=gaps(A[A.N <= 4]),
)
json.dump(summary, open(out_json, 'w'), indent=1)
print(json.dumps(summary, indent=1))
