"""Can FreshRetailNet-LT serve as a test of learning an exogenous season end?
Profiles product exits: for products sold in >= 20 stores with a full listing period of 40-240
days inside the panel, the spread of last-sale dates across stores and the ratio of de-censored
demand in the final week to its peak 7-day average (demand de-censored by the in-stock share of
the 16 trading hours)."""
import json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

t = pq.read_table(sys.argv[1], columns=['store_id', 'product_id', 'dt', 'sale_amount', 'stock_hour6_22_cnt']).to_pandas()
t['dt'] = pd.to_datetime(t.dt)
D0, D1 = t.dt.min(), t.dt.max()
g = t.groupby('product_id').agg(stores=('store_id', 'nunique'), d0=('dt', 'min'), d1=('dt', 'max'))
g['life'] = (g.d1 - g.d0).dt.days
c = g[(g.stores >= 20) & g.life.between(40, 240) & (g.d0 > D0 + pd.Timedelta(days=7)) & (g.d1 < D1 - pd.Timedelta(days=30))]
rows = []
for pid, r in c.iterrows():
    x = t[t.product_id == pid]
    last = x[x.sale_amount > 0].groupby('store_id').dt.max()
    spread = (last.quantile(0.9) - last.quantile(0.1)).days
    frac = 1 - x.stock_hour6_22_cnt / 16
    dem = np.where(frac > 0.25, x.sale_amount / np.clip(frac, 0.25, 1), np.nan)
    w = x.assign(dem=dem).groupby('dt').dem.mean().rolling(7).mean()
    rows.append(dict(product=int(pid), stores=int(r.stores), life_days=int(r.life), end_spread_days=int(spread),
                     final_week_over_peak=float(w.iloc[-7:].mean() / w.max()) if w.max() > 0 else None))
R = pd.DataFrame(rows)
out = dict(n_products=len(R), median_end_spread_days=float(R.end_spread_days.median()),
           share_spread_le7=float((R.end_spread_days <= 7).mean()),
           median_final_over_peak=float(R.final_week_over_peak.median()),
           share_final_over_peak_ge05=float((R.final_week_over_peak >= 0.5).mean()), rows=rows)
json.dump(out, open(sys.argv[2], 'w'), indent=1); print({k: v for k, v in out.items() if k != 'rows'})
