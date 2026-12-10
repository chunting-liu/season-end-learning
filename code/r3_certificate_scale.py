"""The finite-horizon optimality certificate in networks of 8 to 100 stores, and the run time of the
exact subset program for 8, 10 and 12 stores.

Grid: mean rate {0.5, 1, 2}, homogeneous or heterogeneous rates, k/m {0.25, 0.40, 0.55}, hazard
{0.03, 0.08}, H = 30, m = 1; only cells in which some store is profitable in a live period.

Usage (from the repository root): python code/r3_certificate_scale.py results/r3
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, 'code')
from m0 import M0  # noqa: E402
from r1_exact_m0 import cell_lams, certificate, curves_exact  # noqa: E402


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    m, H = 1.0, 30
    rows = []
    for N, lbar, het, k, h in itertools.product([8, 10, 12, 20, 50, 100], [0.5, 1.0, 2.0], ['homog', 'het'],
                                                [0.25, 0.40, 0.55], [0.03, 0.08]):
        lams = cell_lams(N, lbar, het)
        if sum(curves_exact(l, m, k)(1.0)[0] for l in lams) <= 0:
            continue
        t0 = time.perf_counter()
        for _ in range(20):
            c = certificate(lams, m, k, h, H)
        tc = (time.perf_counter() - t0) / 20
        kap = k / (m * (1 - np.exp(-lams)))
        rows.append(dict(N=N, lbar=lbar, het=het, k=k, h=h, Lambda_plus=float(lams[kap < 1 - h].sum()),
                         cert=c['b'], cert_a=c['a'], trivial=c['trivial'], nstar=c['nstar'], t_cert_ms=1000 * tc))
    D = pd.DataFrame(rows)
    D.to_csv(f'{outdir}/cert_scale_cells.csv', index=False)
    tt = []
    for N in [8, 10, 12]:
        t0 = time.perf_counter()
        M = M0(cell_lams(N, 1.0, 'het'), m=m, k=0.40, h=0.05, H=H, grid=4001)
        M.solve_opt()
        tt.append(dict(N=N, t_opt_s=time.perf_counter() - t0, subsets=2 ** N))
    pd.DataFrame(tt).to_csv(f'{outdir}/opt_runtime.csv', index=False)
    S = D.groupby('N').agg(cells=('cert', 'size'), pass_share=('cert', 'mean'), median_Lp=('Lambda_plus', 'median'),
                           max_t_ms=('t_cert_ms', 'max'))
    S.to_csv(f'{outdir}/cert_scale_summary.csv')
    print(S)


if __name__ == '__main__':
    main(sys.argv[1])
