"""Daily version of the M5 seasonal-item episodes.

Uses exactly the items and episode start dates selected by the weekly preparation step
(its metadata file) and extracts DAYS = 7 x 26 days of daily store sales from each start date.
"""
import json
import sys

import numpy as np
import pandas as pd

DAYS = 182
src, meta_w, out_npz, out_meta = sys.argv[1:5]
meta = json.load(open(meta_w))
s = pd.read_csv(f'{src}/sales_train_evaluation.csv')
cal = pd.read_csv(f'{src}/calendar.csv')
X = s.filter(like='d_').values.astype(np.int64)
dates = pd.to_datetime(cal.date[:X.shape[1]]).dt.date.astype(str).values
day_index = {d: i for i, d in enumerate(dates)}
items = s.item_id.values; stores = s.store_id.values
store_list = sorted(set(stores))
episodes, keep = [], []
for e in meta['episodes']:
    idx = np.where(items == e['item'])[0]
    idx = idx[np.argsort([store_list.index(stores[j]) for j in idx])]
    d0 = day_index[e['start']]
    if d0 + DAYS > X.shape[1]:
        continue
    e2 = dict(e); e2['index'] = len(episodes)
    keep.append(e2); episodes.append(X[idx, d0:d0 + DAYS])
meta_d = dict(meta); meta_d['episodes'] = keep; meta_d['horizon_days'] = DAYS
np.savez_compressed(out_npz, demand=np.array(episodes))
json.dump(meta_d, open(out_meta, 'w'), indent=1)
print('episodes', len(episodes))
