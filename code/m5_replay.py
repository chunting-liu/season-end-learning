"""E2/E3: calibrated semi-synthetic study and realised-demand replay on M5 seasonal items.

For each test item-season (years 2014-2015), all fitting uses earlier seasons only:
  * change point of each training episode (department, earlier years): MLE of a
    two-level Poisson model on chain-level weekly sales (level L before tau, theta*L after);
  * prior of tau: Laplace-smoothed empirical pmf of fitted change points in the department;
  * theta: median of fitted post/pre ratios in the department (clipped to [0.02, 0.6]);
  * store rate priors: Gamma(shape A_SHAPE, mean = item-store pre-change mean in earlier
    seasons of the same item).
mode 'replay': realised weekly store sales are the demand.
mode 'semi':  demand is generated from the fitted model (rates and tau drawn from the
              fitted priors), for network sizes N in NS (first N stores in a fixed random order).
mode 'perish', 'perish_sharp': as 'semi' but with perishable stock (salvage at the end of
              every period) and store rates scaled by 1/7 (daily replenishment of a fresh item);
              'perish_sharp' uses a sharp end (theta in {0, 0.05, 0.1}).
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'code')
from netlearn import gamma_grid, simulate_episode  # noqa: E402

A_SHAPE = 2.0
K = 15
THETA_GRID = np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95])
TSB_GRID = [(az, ap) for az in (0.05, 0.1, 0.2, 0.4) for ap in (0.02, 0.05, 0.1, 0.2)]
CAL_Q = [0.5, 0.7, 0.85, 1.0]
TUNE = True
import os
TSB_CENSOR = os.environ.get('TSB_CENSOR', '0') == '1'   # set TSB_CENSOR=1 for the censoring-aware TSB
POLICIES = [x for x in os.environ.get('POLICIES', '').split(',') if x]



# --- forecast-time information set a training episode is eligible only if its
# last day precedes the start of the test season. PURGE=0 restores the original year-label filter.
import datetime as _dt
PURGE = os.environ.get('PURGE', '0') == '1'
EP_DAYS = 26 * 7


def _d(x):
    return _dt.date.fromisoformat(x['start'])


def eligible(x, test):
    if PURGE:
        return x['year'] < test['year'] and _d(x) + _dt.timedelta(days=EP_DAYS - 1) < _d(test)
    return x['year'] < test['year']


def only_filter(tests):
    keys = os.environ.get('ONLY', '')
    if not keys:
        return tests
    ks = set(open(keys).read().split())
    return [e for e in tests if f"{e['item']}:{e['year']}" in ks]

def fit_changepoint(x):
    """MLE of tau in 2..H+1 for x_t ~ Pois(L) (t < tau), Pois(theta L) (t >= tau), 0 <= theta <= 1."""
    H = len(x)
    best = (-np.inf, H + 1, 1.0, x.mean())
    cs = np.cumsum(np.r_[0, x])
    for tau in range(2, H + 2):
        n1 = tau - 1; s1 = cs[n1]
        L = s1 / n1
        if tau <= H:
            n2 = H - n1; s2 = cs[H] - s1
            th = min((s2 / n2) / L, 1.0) if L > 0 else 1.0
        else:
            n2, s2, th = 0, 0.0, 1.0
        if L <= 0:
            continue
        ll = s1 * np.log(L) - n1 * L
        if n2 > 0:
            mu2 = max(th * L, 1e-9)
            ll += s2 * np.log(mu2) - n2 * mu2
        if ll > best[0]:
            best = (ll, tau, th, L)
    return best[1], best[2], best[3]


def fit_priors(demand, meta, test_ep, H):
    it, Y = test_ep['item'], test_ep['year']
    dept = meta['items'][it]['dept']
    taus, ths = [], []
    store_means = []
    for e in meta['episodes']:
        if not eligible(e, test_ep):
            continue
        if meta['items'][e['item']]['dept'] != dept:
            continue
        D = demand[e['index']]
        tau, th, L = fit_changepoint(D.sum(0).astype(float))
        taus.append(tau); ths.append(th)
        if e['item'] == it:
            store_means.append(D[:, :max(tau - 1, 1)].mean(1))
    pt = np.bincount(np.array(taus) - 1, minlength=H + 1)[:H + 1].astype(float) + 0.5
    pt[0] = 0.0  # the season is on in period 1
    pt /= pt.sum()
    theta = float(np.clip(np.median(ths), 0.02, 0.6))
    th_grid = THETA_GRID
    idx = np.abs(np.asarray(ths)[:, None] - th_grid[None, :]).argmin(1)
    ptheta = np.bincount(idx, minlength=len(th_grid)).astype(float) + 0.5
    mu = np.maximum(np.mean(store_means, 0), 0.1)
    cal_stop = int(np.median([t for t, e in zip(taus, [1] * len(taus))]))
    own = [fit_changepoint(demand[e['index']].sum(0).astype(float))[0]
           for e in meta['episodes'] if e['item'] == it and eligible(e, test_ep)]
    if own:
        cal_stop = int(np.median(own))
    return pt, (th_grid, ptheta / ptheta.sum()), mu, cal_stop


def main():
    mode = sys.argv[1]
    npz, metaf, out = sys.argv[2], sys.argv[3], sys.argv[4]
    econ_name = sys.argv[5] if len(sys.argv) > 5 else 'base'
    ECON = {'base': dict(p=1.0, c=0.6, s=0.2, hc=0.005, lead=0),
            'lowmargin': dict(p=1.0, c=0.7, s=0.2, hc=0.005, lead=0),
            'highmargin': dict(p=1.0, c=0.5, s=0.2, hc=0.005, lead=0),
            'nosalvage': dict(p=1.0, c=0.6, s=0.0, hc=0.005, lead=0),
            'lead1': dict(p=1.0, c=0.6, s=0.2, hc=0.005, lead=1),
            'lead1aware': dict(p=1.0, c=0.6, s=0.2, hc=0.005, lead=1, aware=True),
            'lead2aware': dict(p=1.0, c=0.6, s=0.2, hc=0.005, lead=2, aware=True)}[econ_name]
    lead = ECON.pop('lead')
    lead_aware = ECON.pop('aware', False)
    demand = np.load(npz)['demand']
    meta = json.load(open(metaf))
    H = demand.shape[2]
    tests = [e for e in meta['episodes'] if e['year'] >= 2014]
    tests_all = tests
    if mode.startswith('semi') or mode.startswith('perish'):
        tests = tests[::3]   # every third test item-season for the calibrated simulation
    tests = only_filter(tests)
    pols = ['PM', 'PMP', 'IM', 'EI', 'TSB', 'CAL']
    rng = np.random.default_rng(2026)
    rows = []
    NS = [1, 2, 5, 10]
    for j, e in enumerate(tests):
        pt, (thg, pth), mu, cal_stop = fit_priors(demand, meta, e, H)
        theta = float((thg * pth).sum())
        Nall = demand.shape[1]
        grids, wts = [], []
        sc = 0.25 if mode.endswith('slow') else (1.0 / 7 if mode.startswith('perish') else 1.0)
        for i in range(Nall):
            g, w = gamma_grid(A_SHAPE, A_SHAPE / (sc * mu[i]), K)
            grids.append(g); wts.append(w)
        if mode.startswith('semi_sharp') or mode == 'perish_sharp':
            thg, pth = np.array([0.0, 0.05, 0.1]), np.array([0.6, 0.25, 0.15])
        scale = 0.25 if mode.endswith('slow') else (1.0 / 7 if mode.startswith('perish') else 1.0)
        if mode == 'replay':
            cases = [(Nall, list(range(Nall)), demand[e['index']].astype(int), None, None, 0)]
        else:
            perm = rng.permutation(Nall)
            cases = []
            for rep in range(2):
                lam = scale * np.array([rng.gamma(A_SHAPE, mu[i] / A_SHAPE) for i in range(Nall)])
                tau = int(rng.choice(np.arange(1, H + 2), p=pt))
                th_true = float(rng.choice(thg, p=pth))
                Dfull = np.array([[rng.poisson(lam[i] * (1.0 if t < tau else th_true)) for t in range(1, H + 1)] for i in range(Nall)])
                for N in NS:
                    S = sorted(perm[:N])
                    cases.append((N, S, Dfull[S], lam[S], (tau, th_true), rep))
        tuned = {}
        if mode == 'replay' and TUNE:
            # baselines tuned on the item's earlier seasons only (realised sales of those seasons)
            fa_all = dict(prior_tau=pt, grids=grids, wts=wts, w=np.ones(H), theta=thg, ptheta=pth)
            trainD = [demand[x['index']].astype(int) for x in meta['episodes'] if x['item'] == e['item'] and eligible(x, e)]
            own = [fit_changepoint(Dx.sum(0).astype(float))[0] for Dx in trainD]
            taus_cal = np.array(own) if own else np.array([cal_stop])
            def score(pol, kw):
                return sum(simulate_episode(Dx, pol, ECON, fa_all, carry=True, lead=lead, lead_aware=lead_aware, tsb_censor=TSB_CENSOR, **kw)['profit'] for Dx in trainD)
            if trainD:
                tsb_star = max(TSB_GRID, key=lambda o: score('TSB', dict(tsb_alpha=o)))
                q_star = max(CAL_Q, key=lambda q: score('CAL', dict(calendar_stop=int(np.quantile(taus_cal, q)) if q < 1 else H + 1)))
            else:
                tsb_star, q_star = (0.2, 0.1), 0.5
            tuned = {'TSBT': ('TSB', dict(tsb_alpha=tsb_star)),
                     'CALT': ('CAL', dict(calendar_stop=int(np.quantile(taus_cal, q_star)) if q_star < 1 else H + 1))}
        for (N, S, D, lam, tau, rep) in cases:
            fa = dict(prior_tau=pt, grids=[grids[i] for i in S], wts=[wts[i] for i in S], w=np.ones(H), theta=thg, ptheta=pth)
            res = {}
            for name, (base, kw) in [(n_, v_) for n_, v_ in tuned.items() if not POLICIES or n_ in POLICIES]:
                res[name] = simulate_episode(D, base, ECON, fa, carry=True, lead=lead, lead_aware=lead_aware, tsb_censor=TSB_CENSOR, **kw)
            for pol in [q for q in pols + (['ORACLE'] if (mode.startswith('semi') or mode.startswith('perish')) else []) if not POLICIES or q in POLICIES]:
                r = simulate_episode(D, pol, ECON, fa, rates_true=lam, tau_true=tau, carry=not mode.startswith('perish'), lead=lead,
                                     calendar_stop=cal_stop, probe=(pol == 'PMP'), lead_aware=lead_aware, tsb_censor=TSB_CENSOR)
                res[pol] = r
            pinf = (ECON['p'] - ECON['c']) * D.sum()
            if mode.startswith('perish'):
                pass
            for pol, r in res.items():
                rows.append(dict(item=e['item'], year=e['year'], dept=meta['items'][e['item']]['dept'], N=N, rep=rep,
                                 policy=pol, profit=r['profit'], sales=r['sales'], lost=r['lost'], salvaged=r['salvaged'],
                                 ordered=r['ordered'], demand=r['demand'], perfect_info=pinf, theta=theta,
                                 cal_stop=cal_stop, tau=tau[0] if isinstance(tau, tuple) else -1))
        if j % 10 == 0:
            print(j, len(tests), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main()
