"""Prepare M5 seasonal-item episodes for the replay study.

Selection: items whose chain-level sales concentrate in one 13-week window of the
year (share >= SHARE_MIN of annual sales in each of the full selection years 2012 and
2013; items listed in every store from the start of 2012) and with enough volume. For every selected item
and year 2011-2015 an episode spans HZN weeks starting at the first week of the item's
peak window. Output: one array (N stores x HZN weeks) of weekly unit sales per episode,
plus the weekly mean sell price.
"""
import json
import sys

import numpy as np
import pandas as pd

SHARE_MIN = 0.40
HZN = 26
MIN_PEAK_STORE_WEEK = 0.5  # mean weekly units per store in the peak window (selection years)

src = sys.argv[1]           # data dir
out_npz, out_meta = sys.argv[2], sys.argv[3]

s = pd.read_csv(f'{src}/sales_train_evaluation.csv')
cal = pd.read_csv(f'{src}/calendar.csv')
prices = pd.read_csv(f'{src}/sell_prices.csv')
X = s.filter(like='d_').values.astype(float)
dates = pd.to_datetime(cal.date[:X.shape[1]]).reset_index(drop=True)
# Walmart weeks (wm_yr_wk) as weekly index
wk_id = cal.wm_yr_wk[:X.shape[1]].values
uw, start_idx = np.unique(wk_id, return_index=True)
order = np.argsort(start_idx); uw = uw[order]; start_idx = start_idx[order]
W = np.add.reduceat(X, start_idx, axis=1)            # series x weeks
week_start = dates[start_idx].reset_index(drop=True)
full = np.diff(np.r_[start_idx, X.shape[1]]) == 7      # drop partial weeks at the ends
W = W[:, full]; uw = uw[full]; week_start = week_start[full].reset_index(drop=True)
iso = week_start.dt.isocalendar()
woy = iso.week.values.astype(int); yr = iso.year.values.astype(int)

items = s.item_id.values; stores = s.store_id.values
store_list = sorted(set(stores))
meta = {'share_min': SHARE_MIN, 'horizon_weeks': HZN, 'items': {}, 'episodes': []}
episodes = []

first_listing = prices.groupby(['item_id', 'store_id']).wm_yr_wk.min()
fl = first_listing.groupby('item_id').max()          # latest first-listing week across stores
first_wk_2012 = cal.loc[pd.to_datetime(cal.date) >= '2012-01-01', 'wm_yr_wk'].min()
listed_from_start = set(fl[fl <= first_wk_2012].index)
df = pd.DataFrame(W); df['item'] = items
item_tot = df.groupby('item').sum()
SEL = (2012, 2013)
sel_years = np.isin(yr, SEL)
for it, row in item_tot.iterrows():
    v = row.values
    if it not in listed_from_start:
        continue
    agg = np.bincount(woy[sel_years], weights=v[sel_years], minlength=54)[1:54]
    if agg.sum() < 200:
        continue
    circ = np.r_[agg, agg]
    sums = np.array([circ[i:i + 13].sum() for i in range(53)])
    share = sums.max() / agg.sum()
    if share < SHARE_MIN:
        continue
    startwk = int(sums.argmax()) + 1
    # the season must be concentrated in the same window in each selection year separately
    ok = True
    for Ysel in SEL:
        mk = (yr == Ysel)
        a = np.bincount(woy[mk], weights=v[mk], minlength=54)[1:54]
        if a.sum() <= 0:
            ok = False; break
        c2 = np.r_[a, a]
        if c2[startwk - 1:startwk - 1 + 13].sum() / a.sum() < SHARE_MIN - 0.05:
            ok = False; break
    if not ok:
        continue
    idx_item = np.where(items == it)[0]
    # order rows by store
    idx_item = idx_item[np.argsort([store_list.index(stores[j]) for j in idx_item])]
    eps_item = []
    for Y in range(2011, 2016):
        cand = np.where((yr == Y) & (woy == startwk))[0]
        if len(cand) == 0:
            continue
        t0 = cand[0]
        if t0 + HZN > W.shape[1]:
            continue
        D = W[idx_item, t0:t0 + HZN]
        peak = D[:, :13].mean()
        eps_item.append((Y, t0, D, peak))
    sel_peaks = [e[3] for e in eps_item if e[0] in SEL]
    if not sel_peaks or np.mean(sel_peaks) < MIN_PEAK_STORE_WEEK:
        continue
    pr = prices[prices.item_id == it].groupby('wm_yr_wk').sell_price.mean()
    meta['items'][it] = dict(share13=float(share), start_week=startwk, dept=it.rsplit('_', 1)[0],
                             mean_price=float(pr.mean()))
    for (Y, t0, D, peak) in eps_item:
        meta['episodes'].append(dict(item=it, year=int(Y), start=str(week_start[t0].date()), index=len(episodes)))
        episodes.append(D.astype(np.int64))

np.savez_compressed(out_npz, demand=np.array(episodes))
json.dump(meta, open(out_meta, 'w'), indent=1)
print('items', len(meta['items']), 'episodes', len(episodes))
