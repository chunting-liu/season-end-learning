"""Validation check (2013 seasons, not used for testing): daily carry-over replay of PM and TSB on
every fourth 2013 item-season, priors fitted on 2011-2012 only. Also compares the daily change-day
prior with one derived from the weekly fits (spread uniformly over each week)."""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
import m5_daily as MD
import m5_replay as MR

d = np.load(sys.argv[1])['demand']; meta = json.load(open(sys.argv[2]))
dw = np.load(sys.argv[3])['demand']; metaw = json.load(open(sys.argv[4]))
H = d.shape[2]; econ = dict(p=1.0, c=0.6, s=0.2, hc=0.005 / 7); cc = {}
rows = []
for e in [x for x in meta['episodes'] if x['year'] == 2013][::4]:
    pt, (thg, pth), mu, tc, td = MD.fit_priors_daily(d, meta, e, H, cc)
    ptw, _, _, _ = MR.fit_priors(dw, metaw, e, 26)
    ptd = np.zeros(H + 1)
    for wk in range(1, 28):
        if ptw[wk - 1] > 0:
            days = np.arange(7 * (wk - 1) + 1, 7 * wk + 1); days = days[days <= H + 1]
            ptd[days - 1] += ptw[wk - 1] / len(days)
    ptd[0] = 0; ptd /= ptd.sum()
    gr, wt = [], []
    for i in range(d.shape[1]):
        g, w = MD.gamma_grid(2.0, 2.0 / mu[i], 15); gr.append(g); wt.append(w)
    D = d[e['index']].astype(int)
    r = dict(item=e['item'], perfect_info=0.4 * D.sum())
    for name, P_ in [('PM', pt), ('PM_weeklyprior', ptd)]:
        r[name] = MD.run(D, 'PM', econ, dict(prior_tau=P_, grids=gr, wts=wt, w=np.ones(H), theta=thg, ptheta=pth), True)['profit']
    r['TSB'] = MD.run(D, 'TSB', econ, dict(prior_tau=pt, grids=gr, wts=wt, w=np.ones(H), theta=thg, ptheta=pth), True)['profit']
    rows.append(r)
tot = {k: 100 * sum(x[k] for x in rows) / sum(x['perfect_info'] for x in rows) for k in ['PM', 'PM_weeklyprior', 'TSB']}
out = dict(n=len(rows), share=tot)
json.dump(out, open(sys.argv[5], 'w'), indent=1); print(out)
