"""Minimum detectable pooling effect on real demand.

For each replay, the pooling contrast is (summed PM profit - summed IM profit) / summed
perfect-information profit, in points. Its standard error comes from 4000 bootstrap resamples of
M5 items or FreshRetailNet-LT cities (each with all its seasons). The minimum detectable effect is
(z_0.975 + z_0.80) * SE, a two-sided 5% test with 80% power.

Usage (from the repository root): python code/r3_pooling_mde.py results/r3/pooling_mde.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

R = 'results/'
B = 4000
rng = np.random.default_rng(20261210)


def contrast(d, unit, keys, a='PM', b='IM'):
    p = d.pivot_table(index=keys, columns='policy', values='profit', aggfunc='sum')
    pi = d[d.policy == a].groupby(keys)['perfect_info'].sum()
    df = pd.DataFrame({'a': p[a], 'b': p[b], 'pi': pi}).reset_index()
    g = df.groupby(unit)[['a', 'b', 'pi']].sum()
    A, Bv, P = g.a.values, g.b.values, g.pi.values
    n = len(g)
    est = 100 * (A.sum() - Bv.sum()) / P.sum()
    idx = rng.integers(0, n, (B, n))
    bs = 100 * (A[idx].sum(1) - Bv[idx].sum(1)) / P[idx].sum(1)
    se = bs.std(ddof=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    mde = (1.959964 + 0.841621) * se
    return dict(est=round(float(est), 2), lo=round(float(lo), 2), hi=round(float(hi), 2), se=round(float(se), 3),
                mde80=round(float(mde), 2), units=int(n), units_needed_for_1pt=int(np.ceil(n * mde ** 2)))


def main(out):
    res = {}
    for name, f in [('M5 weekly base', 'r1/e3v3_replay_base_purged.csv'),
                    ('M5 daily carry-over', 'r1/e5_daily_replay_purged.csv'),
                    ('M5 daily perishable', 'r1/e5_daily_replay_perish_purged.csv')]:
        res[name] = contrast(pd.read_csv(R + f), 'item', ['item', 'year', 'N', 'rep'])
    fr = pd.read_csv(R + 'r1/e12_frn_forward.csv')
    fr['net'] = fr['product'].astype(str) + '_' + fr['city'].astype(str)
    for r in sorted(fr.rate.unique()):
        res[f'FRN {int(r)} pack/day'] = contrast(fr[fr.rate == r], 'city', ['net', 'city'])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
