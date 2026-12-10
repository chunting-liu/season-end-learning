"""Version with forward split (FORWARD=1: test on 2024 networks, priors and tuning from the
2023 networks only), a city-day weather marker (MARKER=city), a feasible weather-informed stop rule
(WX: stocks like the calendar rule until the day after the city marker is first observed), and a
decomposition of pre-marker zero stock into initially inactive, temporary and terminal store-days.

Replay of weather-ended seasons in FreshRetailNet-LT (perishable, daily, de-censored demand).

For each network and pack size, demand in packs is the de-censored daily demand divided by the
pack size u and rounded with a fixed-seed unbiased dither; u is set so that the median store sells
RATE packs per day in July. Priors come from the other networks only (leave-one-network-out):
  change day: smoothed empirical distribution of the other networks' fitted demand change days;
  decline factor: their fitted post/pre ratios on the seven-point grid;
  store rates: Gamma(shape 2) with mean equal to the store's own July mean (before the window).
Policies: PM, IM, end-ignorant learner, TSB* (censoring-aware, tuned), TSB-floor* (tuned, never
below one pack), TSB-floor-calendar* (one pack until a tuned stop date), Calendar* (tuned stop quantile); tuning uses two synthetic draws from the prior.
Recorded: profit, perfect-information profit, and false abandonment measured against the weather
end recorded by the city's temperature: the share of store-days before that end with no stock.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, 'code')
from netlearn import gamma_grid, simulate_episode  # noqa: E402
from m5_replay import THETA_GRID, A_SHAPE, K  # noqa: E402

TSB_GRID = [(az, ap) for az in (0.05, 0.1, 0.2, 0.4) for ap in (0.02, 0.05, 0.1, 0.2)]
CAL_Q = [0.5, 0.7, 0.85, 1.0]
RATES = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1.0, 2.0, 4.0]
ECON = dict(p=1.0, c=0.6, s=0.2, hc=0.0)


def run(D, pol, fa, lam=None, tau=None, cal_stop=None, tsb=(0.2, 0.1), floor=0, record=False, mult=1.0):
    return simulate_episode(D, pol, ECON, fa, rates_true=lam, tau_true=tau, carry=False, lead=0,
                            calendar_stop=cal_stop, tsb_alpha=tsb, tsb_censor=True, tsb_floor=floor,
                            record_stock=record, tsb_mult=mult)


def main():
    npz, metaf, out = sys.argv[1:4]
    arr = np.load(npz)['demand']; M = json.load(open(metaf)); eps = M['episodes']
    H = arr.shape[2]
    rng_d = np.random.default_rng(31)
    rows = []
    import os
    lim = int(os.environ.get('LIMIT', '0')) or len(eps)
    FORWARD = os.environ.get('FORWARD', '0') == '1'
    MK = os.environ.get('MARKER', 'product')
    tests = [x for x in eps if x['year'] == 2024] if FORWARD else eps
    for e in tests[:lim]:
        others = [o for o in eps if o['year'] == 2023] if FORWARD else [o for o in eps if o['index'] != e['index']]
        cps = np.array([min(o['demand_change_day'], H + 1) for o in others])
        pt = np.bincount(cps - 1, minlength=H + 1)[:H + 1].astype(float) + 0.5 / 7
        pt[0] = 0.0; pt /= pt.sum()
        ths = np.array([o['demand_theta'] for o in others])
        idx = np.abs(ths[:, None] - THETA_GRID[None, :]).argmin(1)
        pth = np.bincount(idx, minlength=len(THETA_GRID)).astype(float) + 0.5; pth /= pth.sum()
        X = arr[e['index']]; X = X[~np.isnan(X).all(1)]
        jul = np.array(e['july_mean'])
        for rate in RATES:
            u = float(np.median(jul)) / rate
            Xu = X / u
            D = (np.floor(Xu) + (rng_d.random(Xu.shape) < (Xu - np.floor(Xu)))).astype(int)
            mu = np.maximum(jul / u, 0.05)
            N = len(mu)
            grids, wts = [], []
            for i in range(N):
                g, w = gamma_grid(A_SHAPE, A_SHAPE / mu[i], K); grids.append(g); wts.append(w)
            fa = dict(prior_tau=pt, grids=grids, wts=wts, w=np.ones(H), theta=THETA_GRID, ptheta=pth)
            # tuning on two synthetic draws from the prior
            rng_t = np.random.default_rng(1000 + e['index'])
            trainD = []
            for _ in range(2):
                lam_tr = np.array([rng_t.gamma(A_SHAPE, mu[i] / A_SHAPE) for i in range(N)])
                tau_tr = int(rng_t.choice(np.arange(1, H + 2), p=pt)); th_tr = float(rng_t.choice(THETA_GRID, p=pth))
                trainD.append(rng_t.poisson(lam_tr[:, None] * np.where(np.arange(1, H + 1) < tau_tr, 1.0, th_tr)[None, :]))
            def tune(pol, options, floor=0):
                best, arg = -np.inf, options[0]
                for o in options:
                    if pol == 'CAL':
                        kw = dict(cal_stop=int(np.quantile(cps, o)) if o < 1 else H + 1)
                    else:
                        kw = dict(tsb=o, floor=floor)
                    v = sum(run(Dtr, pol, fa, **kw)['profit'] for Dtr in trainD)
                    if v > best:
                        best, arg = v, o
                return arg
            POL = [x for x in os.environ.get('POLICIES', '').split(',') if x]
            want = lambda k: (not POL) or (k in POL)
            tsb_s = tune('TSB', TSB_GRID) if want('TSBT') else (0.2, 0.1)
            tsbf_s = tune('TSB', TSB_GRID, floor=1) if want('TSBFT') else (0.2, 0.1)
            q_s = tune('CAL', CAL_Q) if want('CALT') else 0.5
            tm_s, tm_m = (0.2, 0.1), 1.0
            if want('TSBM'):
                bm = -np.inf
                for o_ in TSB_GRID:
                    for m__ in (1.0, 1.25, 1.5, 2.0, 3.0):
                        v_ = sum(run(Dtr, 'TSB', fa, tsb=o_, mult=m__)['profit'] for Dtr in trainD)
                        if v_ > bm:
                            bm, tm_s, tm_m = v_, o_, m__
            best, fc_s, fc_stop = -np.inf, (0.2, 0.1), H + 1
            for o_ in (TSB_GRID if want('TSBFC') else []):
                for q_ in CAL_Q:
                    st_ = int(np.quantile(cps, q_)) if q_ < 1 else H + 1
                    fl_ = np.where(np.arange(1, H + 1) < st_, 1, 0)
                    v_ = sum(run(Dtr, 'TSB', fa, tsb=o_, floor=fl_)['profit'] for Dtr in trainD)
                    if v_ > best:
                        best, fc_s, fc_stop = v_, o_, st_
            m_, k_ = ECON['p'] - ECON['s'], ECON['c'] - ECON['s']
            u_ = np.arange(1, H + 2); h = 1.0 / max(float((pt * u_).sum()) - 1, 1.0)
            kap = k_ / (m_ * (1 - np.exp(-mu))); Lp = float(mu[kap < 1 - h].sum())
            pols = {'PM': ('PM', {}), 'IM': ('IM', {}), 'EI': ('EI', {}), 'TSBT': ('TSB', dict(tsb=tsb_s)),
                    'TSBFT': ('TSB', dict(tsb=tsbf_s, floor=1)),
                    'TSBFC': ('TSB', dict(tsb=fc_s, floor=np.where(np.arange(1, H + 1) < fc_stop, 1, 0))),
                    'TSBM': ('TSB', dict(tsb=tm_s, mult=tm_m)),
                    'CALT': ('CAL', dict(cal_stop=int(np.quantile(cps, q_s)) if q_s < 1 else H + 1))}
            tw = e['weather_end_day_city'] if MK == 'city' else e['weather_end_day']
            tws = e.get('weather_end_day_city_sustained', tw)
            pols['WX'] = ('CAL', dict(cal_stop=min(tw + 1, H + 1)))
            for name, (base, kw) in [(k__, v__) for k__, v__ in pols.items() if want(k__)]:
                r = run(D, base, fa, record=True, **kw)
                st = r['stock']                                   # (N, H) stock held
                pre = st[:, :max(tw - 1, 0)]
                fa_share = float((pre <= 0).mean()) if pre.size else np.nan
                dec = dict(init=0, temp=0, term=0)
                net_stop_day = H + 1
                if pre.size:
                    stocked_any = (st > 0)
                    last_any = np.where(stocked_any.any(0))[0]
                    net_stop_day = int(last_any[-1] + 2) if len(last_any) else 1   # first day after which no store stocks
                    for i in range(st.shape[0]):
                        z = pre[i] <= 0
                        pos = np.where(st[i] > 0)[0]
                        first = pos[0] if len(pos) else H
                        last = pos[-1] if len(pos) else -1
                        for d in np.where(z)[0]:
                            if d < first:
                                dec['init'] += 1
                            elif d > last:
                                dec['term'] += 1
                            else:
                                dec['temp'] += 1
                pre_s = st[:, :max(tws - 1, 0)]
                fa_sus = float((pre_s <= 0).mean()) if pre_s.size else np.nan
                rows.append(dict(index=e['index'], product=e['product'], city=e['city'], year=e['year'], rate=rate, N=N,
                                 policy=name, profit=r['profit'], sales=r['sales'], lost=r['lost'], salvaged=r['salvaged'],
                                 ordered=r['ordered'], demand=r['demand'], perfect_info=(ECON['p'] - ECON['c']) * D.sum(),
                                 unstocked_before_weather_end=fa_share, weather_end_day=tw,
                                 pre_days=int(pre.size), pre_zero_init=dec['init'], pre_zero_temp=dec['temp'], pre_zero_term=dec['term'],
                                 network_stop_day=net_stop_day, network_stop_before_marker=int(net_stop_day < tw),
                                 unstocked_before_sustained=fa_sus, sustained_end_day=tws,
                                 demand_change_day=e['demand_change_day'], Lambda_plus=Lp))
        print(e['index'], len(eps), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main()
