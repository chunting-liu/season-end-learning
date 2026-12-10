"""Exact evaluation in the base model M0 (no belief grid, no Monte Carlo).

For every profitable cell of the exact test bed this computes
  * V_PM   pooled myopic stocking, by a recursion on the deterministic quiet path;
  * V_IM   isolated myopic stocking, the sum of single-store quiet-path recursions;
  * V_ISO  isolated optimal stocking (IM*), the sum of exact single-store optimal values;
  * P_stop probability that PM stops stocking every store by the horizon (event T <= H)
           and the false-abandonment probability b* P(T <= H);
  * the same stopping probabilities per store under IM;
  * the decisive-network certificate of the finite-horizon certificate (tests (a) and (b));
  * the grid OPT value at 4001 and 16001 points. Linear interpolation of a convex value
    function lies above it, so each grid value is an upper bound on the true optimum.
Single-store exactness: with theta = 0 an unstocked period yields no observation and lowers
the belief, so a single store that stops never restarts; the optimal plan is a stopping rule
on the quiet path, solved by backward induction on (period, quiet steps since the last sale).
"""
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, 'code')
from m0 import M0, store_curves  # noqa: E402

ZMAX = 120


def curves_exact(lam, m, k):
    from scipy.stats import poisson
    zs = np.arange(ZMAX)
    pmf = poisson.pmf(zs, lam)
    Emin = np.array([np.sum(np.minimum(zs, y) * pmf) for y in range(ZMAX)])

    def g(pi):
        v = pi * m * Emin - k * np.arange(ZMAX)
        return float(v.max()), float(v[1:].max()), int(v.argmax())
    return g


def phi(b, L, h):
    if L == 0:
        return (1 - h) * b
    e = np.exp(-L)
    return (1 - h) * b * e / (b * e + 1 - b)


def quiet_path(lams, kap, h, H, stop_when_empty=True):
    """Beliefs b_0 = 1-h, b_1, ... along the PM quiet path (stocked set S(b) = {kappa_i < b})."""
    bs, Ls = [], []
    b = 1 - h
    for n in range(H + 1):
        S = kap < b
        L = float(lams[S].sum())
        bs.append(b); Ls.append(L)
        if L == 0 and stop_when_empty:
            break
        b = phi(b, L, h)
    return bs, Ls


def eval_myopic(lams, m, k, h, H):
    """Exact value of pooled myopic stocking for the store set lams (one store gives IM's term).
    Returns value, P(T <= H) (no store stocked in some period t <= H), b*, n*."""
    lams = np.asarray(lams, float)
    kap = k / (m * (1 - np.exp(-lams)))
    gs = [curves_exact(l, m, k) for l in lams]
    G = lambda b: sum(g(b)[0] for g in gs)
    bs, Ls = quiet_path(lams, kap, h, H)
    nstar = len(bs) - 1 if Ls[-1] == 0 else None
    # W[t][n]: value from period t at quiet state n, t = 2..H
    nmax = len(bs)
    W = np.zeros(nmax + 1)
    stopP = np.zeros(nmax + 1)              # probability of reaching an empty state by H
    for t in range(H, 1, -1):
        Wn = np.zeros(nmax + 1); Sn = np.zeros(nmax + 1)
        for n in range(nmax):
            if Ls[n] == 0:
                Wn[n] = 0.0; Sn[n] = 1.0
                continue
            s = bs[n] * (1 - np.exp(-Ls[n]))
            nxt = min(n + 1, nmax - 1) if n + 1 < nmax else n
            Wn[n] = G(bs[n]) + s * W[0] + (1 - s) * W[n + 1 if n + 1 < nmax else n]
            Sn[n] = s * stopP[0] + (1 - s) * stopP[n + 1 if n + 1 < nmax else n]
        W, stopP = Wn, Sn
    V = G(1.0) + (W[0] if H >= 2 else 0.0)
    pstop = stopP[0] if H >= 2 else 0.0
    bstar = bs[-1] if Ls[-1] == 0 else None
    return dict(V=V, P_stop=pstop, bstar=bstar, nstar=nstar, path=bs, Ls=Ls)


def single_store_opt(lam, m, k, h, H):
    """Exact Bayes-optimal value of one store (stopping on the quiet path)."""
    g = curves_exact(lam, m, k)
    bs = [1 - h]
    for _ in range(H + 1):
        bs.append(phi(bs[-1], lam, h))
    U = np.zeros(len(bs) + 1)
    for t in range(H, 1, -1):
        Un = np.zeros(len(bs) + 1)
        for n in range(len(bs) - 1):
            s = bs[n] * (1 - np.exp(-lam))
            Un[n] = max(0.0, g(bs[n])[1] + s * U[0] + (1 - s) * U[n + 1])
        U = Un
    return max(0.0, g(1.0)[1] + (U[0] if H >= 2 else 0.0)) if g(1.0)[1] > -1e18 else 0.0


def certificate(lams, m, k, h, H):
    lams = np.asarray(lams, float)
    kap = k / (m * (1 - np.exp(-lams)))
    if kap.min() >= 1:
        return dict(a=True, b=True, trivial=True, nstar=0, bstar=None, cutoff=None)
    G1 = sum(curves_exact(l, m, k)(1.0)[0] for l in lams)   # live-season value g(1) >= 0 per store
    U2 = (1 - h) * G1 * (1 - (1 - h) ** (H - 1)) / h
    b = 1 - h; n = 0; ok_a = True; windows = []
    while True:
        S = kap < b
        if not S.any() or n > 10000:
            break
        L = lams[S].sum(); out = ~S
        upper = b * (1 + np.exp(-L) * U2 / m)
        windows.append((b, upper))
        if out.any() and np.any(kap[out] < upper):
            ok_a = False
        b = phi(b, L, h); n += 1
    cutoff = kap.min() * m / (m + U2)
    return dict(a=bool(ok_a), b=bool(ok_a and b <= cutoff), b_only=bool(b <= cutoff), trivial=bool(kap.min() >= 1 - h),
                nstar=n, bstar=float(b), cutoff=float(cutoff), U2=float(U2), windows=windows)


def cell_lams(N, lbar, het):
    return np.full(N, lbar) if (het == 'homog' or N == 1) else np.linspace(0.5 * lbar, 1.5 * lbar, N)


def main():
    cells_csv, out_csv, out_json = sys.argv[1:4]
    cells = pd.read_csv(cells_csv)
    rows = []
    for idx, r in cells.iterrows():
        N, H, h, k, m = int(r.N), int(r.H), float(r.h), float(r.k_over_m), 1.0
        lams = cell_lams(N, float(r.lbar), r.het)
        pm = eval_myopic(lams, m, k, h, H)
        ims = [eval_myopic([l], m, k, h, H) for l in lams]
        V_im = sum(x['V'] for x in ims)
        V_iso = sum(single_store_opt(l, m, k, h, H) for l in lams)
        cert = certificate(lams, m, k, h, H)
        t0 = time.time(); M = M0(lams, m=m, k=k, h=h, H=H, grid=16001); M.solve_opt(); t_opt16 = time.time() - t0
        V_opt16 = M.value_at(M.opt_V)
        t0 = time.time(); cert2 = certificate(lams, m, k, h, H); t_cert = time.time() - t0
        rows.append(dict(N=N, lbar=r.lbar, het=r.het, k_over_m=k, h=h, H=H, stocked_rate=r.stocked_rate,
                         V_opt4001=r.V_opt, V_opt16001=V_opt16, V_pm_grid=r.V_pm, V_pmp_grid=r.V_pmp,
                         V_pm=pm['V'], V_im=V_im, V_iso=V_iso, V_im_mc=r.V_im2, V_im_mc_se=r.V_im_se,
                         P_stop_pm=pm['P_stop'], bstar_pm=pm['bstar'] if pm['bstar'] is not None else np.nan,
                         P_fa_pm=(pm['bstar'] * pm['P_stop']) if pm['bstar'] is not None else 0.0,
                         P_stop_im_mean=float(np.mean([x['P_stop'] for x in ims])),
                         P_fa_im_mean=float(np.mean([(x['bstar'] or 0) * x['P_stop'] for x in ims])),
                         storeab_pm_mc=r.storeab_pm, storeab_im_mc=r.storeab_im, netab_pm_mc=r.netab_pm,
                         cert_a=cert['a'], cert_b=cert['b'], cert_trivial=cert['trivial'], cert_nstar=cert['nstar'],
                         t_opt16001=t_opt16, t_cert=t_cert, t_opt4001=r.sec_opt))
        if idx % 20 == 0:
            print(idx, len(cells), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(out_csv, index=False)
    json.dump(dict(n=len(D)), open(out_json, 'w'))


if __name__ == '__main__':
    main()
