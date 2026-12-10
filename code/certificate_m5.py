"""Evaluate the decisive-network certificate (the finite-horizon certificate) on the M5 test networks, weekly and daily,
with the base-model quantities computed from the fitted mean store rates (same fitting and the
same constant-hazard approximation as the regime diagnostic)."""
import json, sys
import numpy as np
from scipy.stats import poisson
sys.path.insert(0, 'code')
import m5_replay as M

demand = np.load(sys.argv[1])['demand']; meta = json.load(open(sys.argv[2]))
Hw = demand.shape[2]; p, c, s = 1.0, 0.6, 0.2; m, k = p - s, c - s


def g1(lam):
    zs = np.arange(int(lam * 3 + 30))
    pmf = poisson.pmf(zs, lam)
    best = 0.0
    for y in range(1, len(zs)):
        v = m * np.sum(np.minimum(zs, y) * pmf) - k * y
        best = max(best, v)
    return best


def certificate(lam, h, H):
    kap = k / (m * (1 - np.exp(-lam)))
    trivial = bool(kap.min() >= 1 - h)
    if kap.min() >= 1:
        return dict(a=True, b=True, nstar=0, trivial=True)
    G = sum(g1(l) for l in lam)
    U2 = (1 - h) * G * (1 - (1 - h) ** (H - 1)) / h
    b = 1 - h; n = 0; ok_a = True
    while True:
        S = kap < b
        if not S.any() or n > 10000:
            break
        L = lam[S].sum()
        out = ~S
        if out.any() and np.any(b * (1 - np.exp(-lam[out])) * (m + np.exp(-L) * U2) > k):
            ok_a = False
        e = np.exp(-L); b = (1 - h) * b * e / (b * e + 1 - b); n += 1
    ok_b = ok_a and b <= kap.min() * m / (m + U2)
    return dict(a=bool(ok_a), b=bool(ok_b), nstar=n, trivial=trivial)


rows = []
for e in [x for x in meta['episodes'] if x['year'] >= 2014]:
    pt, _, mu, _ = M.fit_priors(demand, meta, e, Hw)
    u = np.arange(1, Hw + 2); h0 = 1.0 / max(float((pt * u).sum()) - 1, 1.0)
    for mult in (0.75, 1.0, 1.25):
        h = min(h0 * mult, 0.99)
        for gran, sc, hh, H in [('weekly', 1.0, h, Hw), ('daily', 1 / 7, 1 - (1 - h) ** (1 / 7), 7 * Hw)]:
            r = certificate(mu * sc, hh, H); r.update(item=e['item'], year=e['year'], gran=gran, hazard_mult=mult); rows.append(r)
out = {}
for mult in (0.75, 1.0, 1.25):
    for g in ('weekly', 'daily'):
        R_ = [r for r in rows if r['gran'] == g and r['hazard_mult'] == mult]
        key = g if mult == 1.0 else f'{g}_h{mult}'
        out[key] = dict(n=len(R_), share_a=float(np.mean([r['a'] for r in R_])), share_b=float(np.mean([r['b'] for r in R_])),
                        share_trivial=float(np.mean([r['trivial'] for r in R_])),
                        share_b_nontrivial=float(np.mean([r['b'] and not r['trivial'] for r in R_])))
json.dump(dict(summary=out, rows=rows), open(sys.argv[3], 'w'), indent=1); print(out)
