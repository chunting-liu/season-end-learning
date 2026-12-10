"""Audit of the forecast-time information set in the M5 replays.
Lists test episodes whose eligible training episodes change when eligibility is the date rule
(training episode ends before the test season starts) instead of the year-label rule."""
import json, sys, os, datetime as dt
meta = json.load(open(sys.argv[1])); out_json, out_list = sys.argv[2], sys.argv[3]
D = lambda x: dt.date.fromisoformat(x['start'])
END = lambda x: D(x) + dt.timedelta(days=26 * 7 - 1)
eps = meta['episodes']; dept = lambda x: meta['items'][x['item']]['dept']
tests = [e for e in eps if e['year'] >= 2014]
aff, pairs, per_test, rows = [], 0, [], []
for t in tests:
    old_d = {x['index'] for x in eps if x['year'] < t['year'] and dept(x) == dept(t)}
    new_d = {x['index'] for x in eps if x['year'] < t['year'] and END(x) < D(t) and dept(x) == dept(t)}
    old_i = {x['index'] for x in eps if x['year'] < t['year'] and x['item'] == t['item']}
    new_i = {x['index'] for x in eps if x['year'] < t['year'] and END(x) < D(t) and x['item'] == t['item']}
    overl = [x for x in eps if x['index'] in old_d and END(x) >= D(t)]
    pairs += len(overl)
    changed = (old_d != new_d) or (old_i != new_i)
    rows.append(dict(item=t['item'], year=t['year'], start=t['start'], n_overlap=len(overl), n_train_old=len(old_d),
                     n_train_new=len(new_d), own_old=len(old_i), own_new=len(new_i), changed=changed))
    if changed:
        aff.append(f"{t['item']}:{t['year']}")
by_year = {y: dict(tests=sum(r['year'] == y for r in rows), with_overlap=sum(r['year'] == y and r['n_overlap'] > 0 for r in rows),
                   changed=sum(r['year'] == y and r['changed'] for r in rows)) for y in (2014, 2015)}
res = dict(overlapping_pairs=pairs, max_overlap_one_test=max(r['n_overlap'] for r in rows), by_year=by_year,
           n_changed=len(aff), tests=rows)
json.dump(res, open(out_json, 'w'), indent=1); open(out_list, 'w').write("\n".join(aff))
print(json.dumps({k: v for k, v in res.items() if k != 'tests'}, indent=1))
