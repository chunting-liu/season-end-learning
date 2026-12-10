"""How often are store-day sales censored by stockouts? FreshRetailNet-LT hourly stock flags."""
import json, sys
import pandas as pd
df = pd.read_parquet(sys.argv[1], columns=['store_id', 'product_id', 'dt', 'sale_amount', 'stock_hour6_22_cnt'])
out = dict(rows=int(len(df)), series=int(df.groupby(['store_id', 'product_id']).ngroups),
           share_days_any_stockout=float((df.stock_hour6_22_cnt > 0).mean()),
           share_days_stockout_ge8h=float((df.stock_hour6_22_cnt >= 8).mean()),
           share_zero_sale_days_with_stockout=float(((df.sale_amount == 0) & (df.stock_hour6_22_cnt > 0)).sum() / max((df.sale_amount == 0).sum(), 1)),
           share_zero_sale_days=float((df.sale_amount == 0).mean()))
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(out)
