"""Weather-ended seasons in FreshRetailNet-LT: episodes with an end recorded independently of the retailer.

Unit: a network = (product, city, year) whose stores keep the product listed from mid-July to the
end of December (so the end of demand is not a delisting) and whose de-censored chain demand tracks
the city's temperature (correlation of 7-day means >= 0.7) and falls to at most half of its August
level by December. Demand is de-censored by the in-stock share of the 16 trading hours.
For each network the script stores, for the season window 1 August - 31 December (153 days):
  * de-censored daily demand of up to MAXN stores (those with the most July sales),
  * each store's July mean daily demand (information available before the window starts),
  * the city's daily mean temperature (recorded by the weather service, not by the retailer),
  * the weather end: first day on which the trailing 7-day mean temperature falls below T_END,
  * the demand change day fitted on chain demand (two-level Poisson), for the exogeneity check.
"""
import json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, 'code')
from m5_replay import fit_changepoint  # noqa: E402

MAXN, MIN_STORES = 10, 6
src, out_npz, out_json = sys.argv[1:4]
t = pq.read_table(src, columns=['city_id', 'store_id', 'product_id', 'dt', 'sale_amount',
                                'stock_hour6_22_cnt', 'avg_temperature']).to_pandas()
t['dt'] = pd.to_datetime(t.dt)
frac = 1 - t.stock_hour6_22_cnt / 16
t['dem'] = np.where(frac > 0.25, t.sale_amount / np.clip(frac, 0.25, 1), np.nan)
# one city-day temperature series from every record of the city, independent of the
# product whose sales define a network (the series the planner could observe at the ordering date)
city_temp = t.groupby(['city_id', 'dt']).avg_temperature.mean()
eps, meta = [], []
for yr in (2023, 2024):
    a = t[(t.dt >= f'{yr}-07-01') & (t.dt <= f'{yr}-12-31')]
    g = a.groupby(['product_id', 'city_id', 'store_id']).dt.agg(['min', 'max', 'count'])
    full = g[(g['min'] <= pd.Timestamp(f'{yr}-07-20')) & (g['max'] >= pd.Timestamp(f'{yr}-12-25')) & (g['count'] >= 150)].reset_index()
    nets = full.groupby(['product_id', 'city_id']).store_id.apply(list)
    days = pd.date_range(f'{yr}-08-01', f'{yr}-12-31')
    for (pid, cid), stores in nets.items():
        if len(stores) < MIN_STORES:
            continue
        x = a[(a.product_id == pid) & (a.city_id == cid) & a.store_id.isin(stores)]
        w = x[x.dt >= days[0]]
        d = w.groupby('dt').dem.mean().reindex(days)
        temp = x.groupby('dt').avg_temperature.mean().reindex(pd.date_range(f'{yr}-07-01', f'{yr}-12-31')).interpolate()
        d7, t7 = d.rolling(7).mean(), temp.reindex(days).rolling(7).mean()
        ok = d7.notna() & t7.notna()
        corr = float(np.corrcoef(d7[ok], t7[ok])[0, 1])
        aug, dec = d[f'{yr}-08'].mean(), d[f'{yr}-12'].mean()
        if not (corr >= 0.7 and aug > 0 and dec / aug <= 0.5):
            continue
        jul = x[x.dt < days[0]].groupby('store_id').dem.mean()
        top = list(jul.sort_values(ascending=False).index[:MAXN])
        D = w[w.store_id.isin(top)].pivot_table(index='store_id', columns='dt', values='dem').reindex(index=top, columns=days)
        D = D.T.interpolate(limit_direction='both').T.fillna(0.0).values
        tw = temp.rolling(7).mean().reindex(days).values
        cp, th, L = fit_changepoint(np.nan_to_num(d.values))
        meta.append(dict(index=len(eps), product=int(pid), city=int(cid), year=yr, n_stores_listed=len(stores),
                         stores=[int(s) for s in top], july_mean=[float(jul[s]) for s in top],
                         corr_temp=corr, dec_over_aug=float(dec / aug), demand_change_day=int(cp), demand_theta=float(th),
                         temp7=[None if np.isnan(v) else float(v) for v in tw],
                         temp7_city=[None if np.isnan(v) else float(v) for v in
                                     city_temp.loc[cid].reindex(pd.date_range(f'{yr}-07-01', f'{yr}-12-31')).interpolate()
                                     .rolling(7).mean().reindex(days).values]))
        eps.append(D)
# weather end threshold: median 7-day temperature on the fitted demand change day, 2023 networks only
tch = [m['temp7'][min(m['demand_change_day'], 153) - 1] for m in meta if m['year'] == 2023 and m['demand_change_day'] <= 153]
T_END = float(np.median([v for v in tch if v is not None]))
tchc = [m['temp7_city'][min(m['demand_change_day'], 153) - 1] for m in meta if m['year'] == 2023 and m['demand_change_day'] <= 153]
T_END_CITY = float(np.median([v for v in tchc if v is not None]))
for m in meta:
    tw = np.array([np.nan if v is None else v for v in m['temp7']])
    below = np.where(tw < T_END)[0]
    m['weather_end_day'] = int(below[0] + 1) if len(below) else 154
    twc = np.array([np.nan if v is None else v for v in m['temp7_city']])
    belowc = np.where(twc < T_END_CITY)[0]
    m['weather_end_day_city'] = int(belowc[0] + 1) if len(belowc) else 154
    # sustained marker: first day from which the 7-day city mean stays below the threshold for 14 days
    sus = [d for d in range(len(twc) - 13) if np.all(twc[d:d + 14] < T_END_CITY)]
    m['weather_end_day_city_sustained'] = int(sus[0] + 1) if sus else 154
    # share of the network's de-censored store-days that were imputed (in-stock share <= 25% or missing)

maxn = max(e.shape[0] for e in eps)
arr = np.full((len(eps), maxn, 153), np.nan)
for i, e in enumerate(eps):
    arr[i, :e.shape[0]] = e
np.savez_compressed(out_npz, demand=arr)
json.dump(dict(T_END=T_END, T_END_CITY=T_END_CITY, max_stores=MAXN, episodes=meta), open(out_json, 'w'))
print('networks', len(eps), 'T_END', round(T_END, 2), 'T_END_CITY', round(T_END_CITY, 2), 'by year', pd.Series([m['year'] for m in meta]).value_counts().to_dict())
