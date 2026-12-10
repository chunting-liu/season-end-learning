"""Check: do the three M5 states share one season end?

For every weekly M5 episode, fit the two-level Poisson change point (same estimator as the
replay) separately to the summed sales of each state (CA: stores 0-3, TX: 4-6, WI: 7-9).
Observed statistic: mean over episodes of the spread (max - min) of the three state change
weeks, and the mean WI-minus-TX difference. Null of a common end: the same statistic for
random partitions of the ten stores into groups of sizes 4, 3, 3 (which share the end by
construction of the partition, so differences reflect sampling noise and store heterogeneity).
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'code')
from m5_replay import fit_changepoint  # noqa: E402

rng = np.random.default_rng(20261129)
D = np.load('results/m5_episodes.npz')['demand'].astype(float)  # (E, 10, 26)
H = D.shape[2]
groups = [list(range(0, 4)), list(range(4, 7)), list(range(7, 10))]


def taus(ep, gs):
    return [fit_changepoint(ep[g].sum(0))[0] for g in gs]


keep, obs_spread, obs_wi_tx = [], [], []
for e in range(D.shape[0]):
    ep = D[e]
    tau_chain = fit_changepoint(ep.sum(0))[0]
    if tau_chain > H or min(ep[g].sum() for g in groups) < 30:
        continue
    t = taus(ep, groups)
    keep.append(e)
    obs_spread.append(max(t) - min(t))
    obs_wi_tx.append(t[2] - t[1])
keep = np.array(keep)
obs_spread = np.array(obs_spread, float)
obs_wi_tx = np.array(obs_wi_tx, float)

R = 200
null_mean = np.zeros(R)
for r in range(R):
    s = []
    for e in keep:
        p = rng.permutation(10)
        gs = [list(p[:4]), list(p[4:7]), list(p[7:])]
        t = taus(D[e], gs)
        s.append(max(t) - min(t))
    null_mean[r] = np.mean(s)

out = {
    'n_episodes': int(len(keep)),
    'obs_mean_spread_weeks': round(float(obs_spread.mean()), 2),
    'obs_median_spread_weeks': float(np.median(obs_spread)),
    'null_mean_spread_weeks': round(float(null_mean.mean()), 2),
    'null_q95_spread_weeks': round(float(np.quantile(null_mean, 0.95)), 2),
    'perm_p_spread': float((1 + (null_mean >= obs_spread.mean()).sum()) / (R + 1)),
    'mean_wi_minus_tx_weeks': round(float(obs_wi_tx.mean()), 2),
    'share_wi_later_than_tx': round(float((obs_wi_tx > 0).mean()), 3),
    'share_wi_earlier_than_tx': round(float((obs_wi_tx < 0).mean()), 3),
}
json.dump(out, open('results/state_end_check.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
