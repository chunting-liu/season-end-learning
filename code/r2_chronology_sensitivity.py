"""Residual chronology of the M5 item screen and its sensitivity.

The item screen of m5_prepare.py averages the first 13 weeks of each item's 2013 episode. For 11 items
that window ends in 2014, so the screen uses sales dated after some 2014 forecast origins. A test season
is affected if the screen of its own item or of any donor item (same department, completed earlier
training episode) uses sales on or after the test's first day. This script lists those seasons and
recomputes the replay comparisons (purged results) without them, in two variants:
  S1  drop the affected test seasons;
  S2  also drop every test season of the 11 late-screened items.
Usage: r2_chronology_sensitivity.py m5_episodes_meta.json results_dir out.json"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

meta = json.load(open(sys.argv[1])); RD = sys.argv[2].rstrip('/') + '/'
E = pd.DataFrame(meta['episodes']); E['start'] = pd.to_datetime(E.start)
E['dept'] = E.item.map(lambda i: meta['items'][i]['dept'])
sel = E[E.year == 2013].copy(); sel['elig_end'] = sel.start + pd.Timedelta(days=13 * 7 - 1)
elig = sel.set_index('item').elig_end
late = elig[elig.dt.year >= 2014]
EP = 26 * 7
aff = []
for _, t in E[E.year.isin([2014, 2015])].iterrows():
    donors = E[(E.dept == t.dept) & (E.year < t.year) & (E.start + pd.Timedelta(days=EP - 1) < t.start)]
    bad = sorted(i for i in set(donors.item) | {t['item']} if i in late.index and late[i] >= t.start)
    if bad:
        aff.append(dict(item=t['item'], year=int(t.year), start=str(t.start.date()), screened_items=bad))
out = dict(late_items={k: str(v.date()) for k, v in late.items()}, affected=aff,
           n_late_items=int(len(late)), n_affected=len(aff))
drop1 = {(a['item'], a['year']) for a in aff}
drop2 = drop1 | {(i, y) for i in late.index for y in (2014, 2015)}

def comp(tag, files, drop):
    e = pd.read_csv(RD + files[0])
    if len(files) > 1:
        e = pd.concat([e[~e.policy.isin(['TSB', 'TSBT'])], pd.read_csv(RD + files[1])], ignore_index=True)
    e = e[e.perfect_info > 0]
    e = e[~e.apply(lambda r: (r['item'], int(r['year'])) in drop, axis=1)]
    P = e.pivot_table(index=['item', 'year'], columns='policy', values='profit')
    PI = e[e.policy == 'PM'].set_index(['item', 'year']).perfect_info.reindex(P.index)
    res = dict(seasons=int(len(P)), items=int(P.index.get_level_values(0).nunique()))
    for p in P.columns:
        res[f'share_{p}'] = round(float(100 * P[p].sum() / PI.sum()), 1)
    rng = np.random.default_rng(2029); items = P.index.get_level_values(0).unique().values
    for b in ['IM', 'EI', 'TSBT', 'CALT']:
        if b not in P.columns:
            continue
        g = pd.DataFrame({'d': P.PM - P[b], 'pi': PI}).groupby(level=0).sum()
        bs = [100 * g.d.loc[k].sum() / g.pi.loc[k].sum() for k in (rng.choice(items, len(items)) for _ in range(2000))]
        res[f'pm_minus_{b}'] = [round(float(100 * g.d.sum() / g.pi.sum()), 2), round(float(np.quantile(bs, .025)), 2), round(float(np.quantile(bs, .975)), 2)]
        res[f'wilcoxon_p_{b}'] = float('%.2g' % wilcoxon(P.PM - P[b]).pvalue)
    return res

sets = {s: [f'e3v3_replay_{s}_purged.csv', f'e9_replay_tsbc_{s}_purged.csv'] for s in
        ['base', 'lowmargin', 'highmargin', 'nosalvage', 'lead1', 'lead1aware']}
sets['daily'] = ['e5_daily_replay_purged.csv', 'e9_daily_replay_tsbc_purged.csv']
sets['dailyperish'] = ['e5_daily_replay_perish_purged.csv']
for nm, d in [('all', set()), ('S1', drop1), ('S2', drop2)]:
    out[nm] = {s: comp(s, f, d) for s, f in sets.items()}
json.dump(out, open(sys.argv[3], 'w'), indent=1)
for nm in ['all', 'S1', 'S2']:
    for s in ['base', 'lead1', 'lead1aware', 'daily', 'dailyperish']:
        r = out[nm][s]; print(nm, s, r['seasons'], r['items'], 'PM', r['share_PM'], 'IM', r['share_IM'], 'PM-IM', r.get('pm_minus_IM'), 'PM-EI', r.get('pm_minus_EI'), 'PM-TSBT', r.get('pm_minus_TSBT'))
