"""Worked certificate examples (input -> decision)."""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from r1_exact_m0 import certificate, eval_myopic, single_store_opt
from m0 import M0
out = {}
cases = {'pass': (np.array([1.0, 1.0, 1.0, 1.0]), 0.08, 0.55, 30), 'fail_a': (np.array([1.0, 1.0, 1.0, 1.0]), 0.05, 0.40, 30),
         'slow_single_pass': (np.array([0.8]), 0.35, 0.33, 30), 'reversal_R2': (np.array([0.8, 0.8]), 0.05, 0.22, 30),
         'reversal_R1': (np.array([1.0, 1.0, 1.0]), 0.03, 0.40, 30), 'hazard_membership_h02': (np.array([1.0]), 0.2, 0.40, 30),
         'hazard_membership_h05': (np.array([1.0]), 0.5, 0.40, 30)}
for name, (lams, h, k, H) in cases.items():
    c = certificate(lams, 1.0, k, h, H); pm = eval_myopic(lams, 1.0, k, h, H)
    im = sum(eval_myopic([l], 1.0, k, h, H)['V'] for l in lams); iso = sum(single_store_opt(l, 1.0, k, h, H) for l in lams)
    M = M0(lams, m=1.0, k=k, h=h, H=H, grid=16001); M.solve_opt(); ub = M.value_at(M.opt_V)
    kap = k / (1 - np.exp(-lams))
    out[name] = dict(lams=lams.tolist(), h=h, k_over_m=k, H=H, kappa=kap.tolist(), in_S=(kap < 1 - h).tolist(),
                     Lambda_plus=float(lams[kap < 1 - h].sum()), path=[float(b) for b in pm['path']], nstar=c['nstar'],
                     bstar=c['bstar'], U2=c.get('U2'), cutoff=c['cutoff'], windows=[[float(a), float(b)] for a, b in c.get('windows', [])],
                     test_a=c['a'], test_b=c['b'], V_PM=pm['V'], V_IM=im, V_ISO=iso, V_OPT_UB=ub, P_stop=pm['P_stop'])
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for k_, v in out.items():
    print(k_, {x: (round(y, 5) if isinstance(y, float) else y) for x, y in v.items() if x not in ('windows',)})
