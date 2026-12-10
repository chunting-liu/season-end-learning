"""Regime diagnostic on M5 test item-seasons: the network stocked rate Lambda+ (Theorem 2) and
the single-store trap probability at weekly and daily granularity, using priors fitted on
earlier seasons only (same fitting as the replay)."""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
import m5_replay as M

demand = np.load(sys.argv[1])['demand']; meta = json.load(open(sys.argv[2]))
H = demand.shape[2]; p, c, s = 1.0, 0.6, 0.2; m, k = p - s, c - s
rows = []
for e in [x for x in meta['episodes'] if x['year'] >= 2014]:
    pt, (thg, pth), mu, cs = M.fit_priors(demand, meta, e, H)
    u = np.arange(1, H + 2); mean_tau = float((pt * u).sum())
    h = 1.0 / max(mean_tau - 1, 1.0)
    for gran, sc in [('weekly', 1.0), ('daily', 1.0 / 7)]:
        hh = h if gran == 'weekly' else 1 - (1 - h) ** (1 / 7)
        lam = mu * sc
        kap = k / (m * (1 - np.exp(-lam)))
        Lp = float(lam[kap < 1 - hh].sum())
        # single-store trap probability for the median store (H = infinity form of Theorem 1: b*)
        i = int(np.argsort(lam)[len(lam) // 2]); ki = kap[i]
        if ki < 1 - hh:
            b = 1 - hh
            while b > ki:
                e_ = np.exp(-lam[i]); b = (1 - hh) * b * e_ / (b * e_ + 1 - b)
            bstar = b
        else:
            bstar = 1 - hh
        rows.append(dict(item=e['item'], year=e['year'], gran=gran, h=hh, Lambda_plus=Lp,
                         stores_stocked=int((kap < 1 - hh).sum()), median_store_bstar=bstar))
import pandas as pd
d = pd.DataFrame(rows); d.to_csv(sys.argv[3], index=False)
summ = {g: dict(median_Lambda_plus=float(x.Lambda_plus.median()), share_Lambda_plus_gt6=float((x.Lambda_plus > 6).mean()),
                median_store_bstar=float(x.median_store_bstar.median()), n=int(len(x))) for g, x in d.groupby('gran')}
json.dump(summ, open(sys.argv[4], 'w'), indent=1); print(summ)
