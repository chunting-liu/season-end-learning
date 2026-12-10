"""Diagnostics of the FreshRetailNet-LT reconstruction and of the weather marker.

For the networks of frn_weather_r1_meta.json this reports
  * the share of store-days (1 Aug - 31 Dec, selected stores) whose demand is not reconstructed from the
    day's own record (in-stock share of the 16 trading hours at most a quarter, or no record) and is
    therefore interpolated between neighbouring days or, when a store has no usable day, set to zero;
  * the share of reconstructed store-days that were partly censored (in-stock share below one);
  * whether the city marker could use later temperatures: the city series is linearly interpolated over
    missing days, so the marker is recomputed with a series that only carries the last observed value
    forward, and the networks whose marker day changes are counted.
Usage: r2_frn_diagnostics.py train.parquet frn_weather_r1_meta.json T_end out.json"""
import json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

src, meta_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
M = json.load(open(meta_p)); T_END = M['T_END_CITY']; E = M['episodes']
t = pq.read_table(src, columns=['city_id', 'store_id', 'product_id', 'dt', 'sale_amount', 'stock_hour6_22_cnt',
                                'avg_temperature']).to_pandas()
t['dt'] = pd.to_datetime(t.dt); frac = 1 - t.stock_hour6_22_cnt / 16
t['ok'] = frac > 0.25; t['partial'] = (frac > 0.25) & (frac < 1)
city_temp = t.groupby(['city_id', 'dt']).avg_temperature.mean()
res = []
for e in E:
    yr = e['year']; days = pd.date_range(f'{yr}-08-01', f'{yr}-12-31')
    x = t[(t.product_id == e['product']) & (t.city_id == e['city']) & t.store_id.isin(e['stores']) & (t.dt >= days[0]) & (t.dt <= days[-1])]
    ok = x.pivot_table(index='store_id', columns='dt', values='ok', aggfunc='max').reindex(index=e['stores'], columns=days)
    part = x.pivot_table(index='store_id', columns='dt', values='partial', aggfunc='max').reindex(index=e['stores'], columns=days)
    okv = ok.fillna(False).astype(bool).values
    zero_rows = int((~okv.any(1)).sum())
    full = pd.date_range(f'{yr}-07-01', f'{yr}-12-31')
    raw = city_temp.loc[e['city']].reindex(full)
    lin = raw.interpolate().rolling(7).mean().reindex(days).values
    causal = raw.ffill().rolling(7).mean().reindex(days).values
    def marker(v):
        below = np.where(v < T_END)[0]
        return int(below[0]) + 1 if len(below) else len(days) + 1
    res.append(dict(index=e['index'], year=yr, store_days=int(okv.size), filled=int((~okv).sum()), zero_store_rows=zero_rows,
                    partial=int(part.fillna(False).astype(bool).values.sum()), reconstructed=int(okv.sum()),
                    city_missing_days=int(raw.isna().sum()), marker_lin=marker(lin), marker_causal=marker(causal),
                    marker_meta=e.get('weather_end_day_city')))
R = pd.DataFrame(res)
out = {}
for nm, g in [('all', R), ('forward2024', R[R.year == 2024])]:
    out[nm] = dict(networks=int(len(g)), filled_share=float(g.filled.sum() / g.store_days.sum()),
                   filled_share_max_network=float((g.filled / g.store_days).max()),
                   zero_store_rows=int(g.zero_store_rows.sum()), partial_share_of_reconstructed=float(g.partial.sum() / g.reconstructed.sum()),
                   networks_with_city_gaps=int((g.city_missing_days > 0).sum()), city_missing_days_total=int(g.city_missing_days.sum()),
                   marker_changes_if_causal=int((g.marker_lin != g.marker_causal).sum()),
                   marker_lin_matches_meta=int((g.marker_lin == g.marker_meta).sum()))
out['rows'] = res
json.dump(out, open(out_p, 'w'), indent=1, default=int)
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
