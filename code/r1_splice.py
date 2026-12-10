"""Build purged replay files. Replay modes use realized sales only (no random draws),
so rows of the test episodes whose training set did not change are identical under the purge; rows
of the affected episodes come from the purged rerun."""
import sys
import pandas as pd
orig, aff, affected_list, out = sys.argv[1:5]
A = set(open(affected_list).read().split())
O = pd.read_csv(orig); N = pd.concat([pd.read_csv(f_) for f_ in aff.split(',')], ignore_index=True)   # one or more rerun files
N = N[N.policy.isin(O.policy.unique())]   # reruns may hold extra policy variants; keep the original set
key = O.item + ':' + O.year.astype(str)
keep = O[~key.isin(A)]
got = set(N.item + ':' + N.year.astype(str))
assert got <= A, 'rerun contains unaffected episodes'
missing = {k for k in A if k in set(key)} - got
assert not missing, f'missing reruns: {sorted(missing)[:5]}'
out_df = pd.concat([keep, N[O.columns]], ignore_index=True).sort_values(['year', 'item']).reset_index(drop=True)
assert len(out_df) == len(O), (len(out_df), len(O))
out_df.to_csv(out, index=False)
print(out, len(out_df), 'rows;', len(N), 'replaced')
