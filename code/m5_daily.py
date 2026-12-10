"""Daily-granularity studies on the M5 seasonal items (one period = one day, 182-day season).

Priors are fitted exactly as in the weekly study, but on daily data and with the change time
measured in days (department change points of earlier seasons, Laplace smoothing spread over
days). For every test item-season the script also records the regime diagnostic Lambda+
(Theorem 2) computed from the fitted daily rates.

modes
  replay        realised daily store sales, carry-over stock, zero lead time.
  replay_perish realised daily store sales with perishable stock (salvaged at the end of every
                day): the counterfactual of managing the same demand as a fresh item.
  replay_dow    as 'replay', with a day-of-week profile (fitted on the item's earlier seasons,
                else the department's) as the known within-season profile w of every policy.
  perish        calibrated perishable networks: rates, change day and decline drawn from the
                fitted priors; stock is salvaged at the end of every day; N in {1, 2, 5, 10}.
  perish_end    as 'perish' with the drawn change day shifted 21 days later (end misspecified only).
  perish_disp   as 'perish' with store rates drawn with Gamma shape 0.8 (dispersion misspecified only).
  perish_mis    as 'perish' but the data are drawn from a misspecified model: the change day
                is shifted 21 days later and store rates are Gamma with shape 0.8 (more
                dispersed) instead of 2; the learners keep the fitted prior.
Baselines tuned on training seasons only: TSBT (TSB with smoothing constants chosen from a
grid) and CALT (calendar stop at the change-day quantile chosen from a grid).
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'code')
from netlearn import gamma_grid, simulate_episode  # noqa: E402
from m5_replay import fit_changepoint, A_SHAPE, K, THETA_GRID, eligible, only_filter  # noqa: E402

TSB_GRID = [(az, ap) for az in (0.05, 0.1, 0.2, 0.4) for ap in (0.02, 0.05, 0.1, 0.2)]
CAL_Q = [0.5, 0.7, 0.85, 1.0]
NS = [1, 2, 5, 10]


def fit_priors_daily(demand, meta, test_ep, H, cp_cache):
    it, Y = test_ep['item'], test_ep['year']
    dept = meta['items'][it]['dept']
    taus, ths, store_means, own = [], [], [], []
    for e in meta['episodes']:
        if (not eligible(e, test_ep)) or meta['items'][e['item']]['dept'] != dept:
            continue
        D = demand[e['index']]
        if e['index'] not in cp_cache:
            cp_cache[e['index']] = fit_changepoint(D.sum(0).astype(float))
        tau, th, L = cp_cache[e['index']]
        taus.append(tau); ths.append(th)
        if e['item'] == it:
            store_means.append(D[:, :max(tau - 1, 1)].mean(1)); own.append(tau)
    pt = np.bincount(np.array(taus) - 1, minlength=H + 1)[:H + 1].astype(float) + 0.5 / 7
    pt[0] = 0.0
    pt /= pt.sum()
    idx = np.abs(np.asarray(ths)[:, None] - THETA_GRID[None, :]).argmin(1)
    ptheta = np.bincount(idx, minlength=len(THETA_GRID)).astype(float) + 0.5
    mu = np.maximum(np.mean(store_means, 0), 0.1 / 7)
    taus_cal = own if own else taus
    return pt, (THETA_GRID, ptheta / ptheta.sum()), mu, np.array(taus_cal), np.array(taus)


def fit_dow(demand, meta, test_ep, cp_cache):
    it, Y = test_ep['item'], test_ep['year']
    dept = meta['items'][it]['dept']
    eps = [e for e in meta['episodes'] if eligible(e, test_ep) and e['item'] == it]
    if not eps:
        eps = [e for e in meta['episodes'] if eligible(e, test_ep) and meta['items'][e['item']]['dept'] == dept]
    num = np.zeros(7); den = np.zeros(7)
    for e in eps:
        x = demand[e['index']].sum(0).astype(float)
        tau = cp_cache.get(e['index'], fit_changepoint(x))[0]
        pre = x[:max(tau - 1, 7)]
        lvl = pre.mean()
        if lvl <= 0:
            continue
        for d in range(7):
            num[d] += pre[d::7].sum() / lvl; den[d] += len(pre[d::7])
    prof = np.where(den > 0, num / np.maximum(den, 1), 1.0)
    return prof / prof.mean()


def lambda_plus(mu, pt, econ):
    m, k = econ['p'] - econ['s'], econ['c'] - econ['s']
    u = np.arange(1, len(pt) + 1); h = 1.0 / max(float((pt * u).sum()) - 1, 1.0)
    kap = k / (m * (1 - np.exp(-mu)))
    return float(mu[kap < 1 - h].sum()), h


import os
POLICIES = [x for x in os.environ.get('POLICIES', '').split(',') if x]
TSB_CENSOR = os.environ.get('TSB_CENSOR', '1') == '1'   # censoring-aware TSB ; TSB_CENSOR=0 reproduces the first-round runs


def run(D, pol, econ, fa, carry, lam=None, tau=None, cal_stop=None, tsb=(0.2, 0.1), floor=0, mult=1.0):
    base = 'PM' if pol == 'PMP' else pol
    return simulate_episode(D, 'PMP' if pol == 'PMP' else base, econ, fa, rates_true=lam, tau_true=tau, carry=carry, lead=0,
                            calendar_stop=cal_stop, tsb_alpha=tsb, probe=(pol == 'PMP'), tsb_censor=TSB_CENSOR, tsb_floor=floor, tsb_mult=mult)


def main():
    mode, npz, metaf, out = sys.argv[1:5]
    econ = dict(p=1.0, c=0.6, s=0.2, hc=0.005 / 7)
    demand = np.load(npz)['demand']; meta = json.load(open(metaf))
    H = demand.shape[2]
    tests = [e for e in meta['episodes'] if e['year'] >= 2014]
    if mode.startswith('perish'):
        tests = tests[::3]
    tests = only_filter(tests)
    carry = mode in ('replay', 'replay_dow')
    rng = np.random.default_rng(2027)
    cp_cache = {}
    rows = []
    for j, e in enumerate(tests):
        pt, (thg, pth), mu, taus_cal, taus_dept = fit_priors_daily(demand, meta, e, H, cp_cache)
        Nall = demand.shape[1]
        grids, wts = [], []
        for i in range(Nall):
            g, w = gamma_grid(A_SHAPE, A_SHAPE / mu[i], K); grids.append(g); wts.append(w)
        Lp, h = lambda_plus(mu, pt, econ)
        W = np.tile(fit_dow(demand, meta, e, cp_cache), H // 7 + 1)[:H] if mode == 'replay_dow' else np.ones(H)
        fa_all = dict(prior_tau=pt, grids=grids, wts=wts, w=W, theta=thg, ptheta=pth)
        # ---- tune TSB and the calendar quantile on training seasons of the same item (else department)
        train = [x for x in meta['episodes'] if x['item'] == e['item'] and eligible(x, e)]
        if mode.startswith('perish'):
            # synthetic training draws from the fitted prior (the learners' information)
            trainD = []; train_tau = []
            for _ in range(2):
                lam_tr = np.array([rng.gamma(A_SHAPE, mu[i] / A_SHAPE) for i in range(Nall)])
                tau_tr = int(rng.choice(np.arange(1, H + 2), p=pt)); th_tr = float(rng.choice(thg, p=pth))
                trainD.append(rng.poisson(lam_tr[:, None] * np.where(np.arange(1, H + 1) < tau_tr, 1.0, th_tr)[None, :]))
                train_tau.append(tau_tr)
        else:
            trainD = [demand[x['index']] for x in train]
        def tune(policy, options):
            best, arg = -np.inf, options[0]
            for o in options:
                tot = 0.0
                for Dtr in trainD:
                    kw = dict(tsb=o) if policy in ('TSB', 'TSBF') else dict(cal_stop=int(np.quantile(taus_cal, o)) if o < 1 else H + 1)
                    if policy == 'TSBF':
                        kw['floor'] = 1
                    tot += run(Dtr.astype(int), 'TSB' if policy == 'TSBF' else policy, econ, fa_all, carry, **kw)['profit']
                if tot > best:
                    best, arg = tot, o
            return arg
        tsb_star = tune('TSB', TSB_GRID) if trainD else (0.2, 0.1)
        tsbf_star = tune('TSBF', TSB_GRID) if (trainD and (not POLICIES or 'TSBFT' in POLICIES)) else (0.2, 0.1)
        # TSB with a tuned forecast multiplier (safety factor) in addition to tuned smoothing (TSBM)
        tm_star, tm_mult = (0.2, 0.1), 1.0
        if trainD and (not POLICIES or 'TSBM' in POLICIES):
            best = -np.inf
            for o_ in TSB_GRID:
                for m_ in (1.0, 1.25, 1.5, 2.0, 3.0):
                    v_ = sum(run(Dtr.astype(int), 'TSB', econ, fa_all, carry, tsb=o_, mult=m_)['profit'] for Dtr in trainD)
                    if v_ > best:
                        best, tm_star, tm_mult = v_, o_, m_
        # TSB with a one-unit floor exactly while the season is live (true end known; an upper bound
        # on what any floor rule can achieve; perish modes only)
        fo_star = (0.2, 0.1)
        if mode.startswith('perish') and trainD and (not POLICIES or 'TSBFO' in POLICIES):
            best = -np.inf
            for o_ in TSB_GRID:
                v_ = sum(run(Dtr.astype(int), 'TSB', econ, fa_all, carry, tsb=o_, floor=np.where(np.arange(1, H + 1) < ttr, 1, 0))['profit']
                         for Dtr, ttr in zip(trainD, train_tau))
                if v_ > best:
                    best, fo_star = v_, o_
        # TSB with a one-unit floor until a tuned calendar date, no floor afterwards (TSBFC)
        fc_star, fc_stop = (0.2, 0.1), H + 1
        if trainD and (not POLICIES or 'TSBFC' in POLICIES):
            best = -np.inf
            for o_ in TSB_GRID:
                for q_ in CAL_Q:
                    st_ = int(np.quantile(taus_cal, q_)) if q_ < 1 else H + 1
                    fl_ = np.where(np.arange(1, H + 1) < st_, 1, 0)
                    v_ = sum(run(Dtr.astype(int), 'TSB', econ, fa_all, carry, tsb=o_, floor=fl_)['profit'] for Dtr in trainD)
                    if v_ > best:
                        best, fc_star, fc_stop = v_, o_, st_
        q_star = tune('CAL', CAL_Q) if trainD else 0.5
        cal_med = int(np.median(taus_cal))
        cal_t = int(np.quantile(taus_cal, q_star)) if q_star < 1 else H + 1
        # ---- cases
        if mode.startswith('replay'):
            cases = [(Nall, list(range(Nall)), demand[e['index']].astype(int), None, None, 0)]
        else:
            perm = rng.permutation(Nall); cases = []
            for rep in range(2):
                shape = 0.8 if mode in ('perish_mis', 'perish_disp') else A_SHAPE
                shift = 21 if mode in ('perish_mis', 'perish_end') else 0
                lam = np.array([rng.gamma(shape, mu[i] / shape) for i in range(Nall)])
                tau = min(int(rng.choice(np.arange(1, H + 2), p=pt)) + shift, H + 1)
                th_true = float(rng.choice(thg, p=pth))
                prof = np.where(np.arange(1, H + 1) < tau, 1.0, th_true)
                Dfull = rng.poisson(lam[:, None] * prof[None, :])
                for N in NS:
                    S = sorted(perm[:N])
                    cases.append((N, S, Dfull[S], lam[S], (tau, th_true), rep))
        for (N, S, D, lam, tau, rep) in cases:
            fa = dict(prior_tau=pt, grids=[grids[i] for i in S], wts=[wts[i] for i in S], w=W, theta=thg, ptheta=pth)
            pols = {'PM': {}, 'IM': {}, 'EI': {}, 'TSB': {}, 'TSBT': dict(tsb=tsb_star), 'CAL': dict(cal_stop=cal_med),
                    'CALT': dict(cal_stop=cal_t), 'TSBF': dict(floor=1), 'TSBFT': dict(tsb=tsbf_star, floor=1),
                    'TSBFC': dict(tsb=fc_star, floor=np.where(np.arange(1, H + 1) < fc_stop, 1, 0)),
                    'TSBM': dict(tsb=tm_star, mult=tm_mult)}
            if mode.startswith('perish'):
                pols['TSBFO'] = dict(tsb=fo_star, floor=np.where(np.arange(1, H + 1) < tau[0], 1, 0))
            if mode.startswith('perish'):
                pols['ORACLE'] = {}
                pols['PMP'] = {}
            if POLICIES:
                pols = {k: v for k, v in pols.items() if k in POLICIES}
            mu_S = mu[S]; Lp_S, _ = lambda_plus(mu_S, pt, econ)
            for name, kw in pols.items():
                base = {'TSBT': 'TSB', 'CALT': 'CAL', 'TSBF': 'TSB', 'TSBFT': 'TSB', 'TSBFC': 'TSB', 'TSBFO': 'TSB', 'TSBM': 'TSB'}.get(name, name)
                r = run(D, base, econ, fa, carry, lam=lam, tau=tau, **kw)
                rows.append(dict(item=e['item'], year=e['year'], N=N, rep=rep, policy=name, profit=r['profit'],
                                 sales=r['sales'], lost=r['lost'], salvaged=r['salvaged'], ordered=r['ordered'],
                                 demand=r['demand'], perfect_info=(econ['p'] - econ['c']) * D.sum(),
                                 Lambda_plus=Lp_S, Lambda_plus_all=Lp, h=h, tsb_star=str(tsb_star), cal_q=q_star,
                                 tau=tau[0] if isinstance(tau, tuple) else -1))
        print(j, len(tests), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main()
