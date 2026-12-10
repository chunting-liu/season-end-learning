"""Base model M0: known rates, absorbing season end (theta = 0), perishable stock.

Exact computations on a belief grid:
  * OPT: Bayes-optimal value (DP over pooled belief and stocked sets)
  * PM:  pooled myopic policy value (exact policy evaluation)
  * PMP: PM with probes, by backward induction over a restricted action set: in any period
         in which PM stocks no store, PMP may stock one unit at one store j, choosing whether
         and where by comparing g_j^+(pi) + E[V_PMP(next)] with PM's action (the continuation
         is PMP's own value, so probes may recur along the quiet path)
  * ORACLE: value with the season state observed each period (closed form)
Monte Carlo (superseded in by the exact evaluation in r1_exact_m0.py):
  * IM: isolated myopic (each store learns only from its own sales)
  * abandonment probabilities (stocking nothing while the season is on)
"""
from __future__ import annotations

import itertools
import numpy as np
from scipy.stats import poisson

ZMAX = 120


def store_curves(lam, m, k, P):
    """g(pi) = max_y>=0 [pi m E min(D,y) - k y], g+(pi) = max_y>=1 [...], y_m(pi)."""
    zs = np.arange(ZMAX)
    pmf = poisson.pmf(zs, lam)
    ys = np.arange(ZMAX)
    Emin = np.array([np.sum(np.minimum(zs, y) * pmf) for y in ys])
    vals = P[:, None] * m * Emin[None, :] - k * ys[None, :]
    g = vals.max(1)
    ym = vals.argmax(1)          # smallest maximiser (argmax returns first)
    gplus = vals[:, 1:].max(1)
    return g, gplus, ym, Emin


class M0:
    def __init__(self, lams, m=1.0, k=0.4, h=0.05, H=30, grid=4001):
        self.lams = np.asarray(lams, float)
        self.N = len(self.lams)
        self.m, self.k, self.h, self.H = m, k, h, H
        self.P = np.linspace(0.0, 1.0, grid)
        self.G = grid
        cur = [store_curves(l, m, k, self.P) for l in self.lams]
        self.g = np.array([c[0] for c in cur])
        self.gp = np.array([c[1] for c in cur])
        self.ym = np.array([c[2] for c in cur])
        self.Emin = [c[3] for c in cur]
        self.kappa = k / (m * (1 - np.exp(-self.lams)))

    # ---- transitions -------------------------------------------------------
    def _cont(self, V, Lam):
        """E[V(pi')] given current belief grid P and stocked rate Lam."""
        P, h = self.P, self.h
        if Lam == 0:
            return np.interp(P * (1 - h), P, V)
        e = np.exp(-Lam)
        pz = P * e + (1 - P)
        post = (1 - h) * P * e / np.maximum(pz, 1e-300)
        return (1 - pz) * np.interp(1 - h, P, V) + pz * np.interp(post, P, V)

    # ---- OPT ---------------------------------------------------------------
    def solve_opt(self, max_subsets=None):
        N = self.N
        subsets = [S for r in range(N + 1) for S in itertools.combinations(range(N), r)]
        R = np.array([self.gp[list(S)].sum(0) if S else np.zeros(self.G) for S in subsets])
        Lams = np.array([self.lams[list(S)].sum() if S else 0.0 for S in subsets])
        V = np.zeros(self.G)
        Vs = [V]
        pol = []
        for t in range(self.H, 0, -1):
            Q = np.array([R[a] + self._cont(V, Lams[a]) for a in range(len(subsets))])
            a_star = Q.argmax(0)
            V = Q.max(0)
            Vs.append(V); pol.append(a_star)
        self.opt_V = Vs[::-1]          # opt_V[t-1] = V_t, opt_V[H] = 0
        self.opt_pol = pol[::-1]
        self.subsets = subsets
        return self.opt_V[0]

    # ---- PM and PMP --------------------------------------------------------
    def pm_sets(self):
        stocked = self.ym > 0           # (N, G)
        Lam = (stocked * self.lams[:, None]).sum(0)
        return stocked, Lam

    def _cont_vec(self, V, Lam_vec):
        P, h = self.P, self.h
        e = np.exp(-Lam_vec)
        pz = P * e + (1 - P)
        post = np.where(Lam_vec > 0, (1 - h) * P * e / np.maximum(pz, 1e-300), (1 - h) * P)
        sale = np.where(Lam_vec > 0, 1 - pz, 0.0)
        nos = np.where(Lam_vec > 0, pz, 1.0)
        return sale * np.interp(1 - h, P, V) + nos * np.interp(post, P, V)

    def solve_pm(self, probe=False):
        stocked, Lam = self.pm_sets()
        Rpm = self.g.sum(0)
        V = np.zeros(self.G); Vs = [V]; probe_used = []
        for t in range(self.H, 0, -1):
            Vpm_now = Rpm + self._cont_vec(V, Lam)
            if probe:
                empty = Lam == 0
                best = Vpm_now.copy(); used = np.full(self.G, -1)
                for j in range(self.N):
                    Qj = self.gp[j] + self._cont(V, self.lams[j])
                    better = empty & (Qj > best + 1e-12)
                    best = np.where(better, Qj, best); used = np.where(better, j, used)
                Vnow = best; probe_used.append(used)
            else:
                Vnow = Vpm_now
            V = Vnow; Vs.append(V)
        Vs = Vs[::-1]
        if probe:
            self.pmp_V = Vs; self.pmp_probe = probe_used[::-1]
        else:
            self.pm_V = Vs
        return Vs[0]

    # ---- oracle ------------------------------------------------------------
    def oracle_value(self, pi1=1.0):
        """Season state observed: stock y_m(1) while on, 0 afterwards."""
        on_profit = self.g[:, -1].sum()   # g at pi = 1
        h, H = self.h, self.H
        exp_on_periods = sum(pi1 * (1 - h) ** (t - 1) for t in range(1, H + 1))
        return on_profit * exp_on_periods

    def value_at(self, Vlist, pi1=1.0):
        return float(np.interp(pi1, self.P, Vlist[0]))

    # ---- Monte Carlo -------------------------------------------------------
    def simulate(self, policy, reps=20000, seed=0, pi1=1.0):
        """Returns mean profit and P(stock nothing in some period while season on).
        policy in {'PM','PMP','IM','OPT'}."""
        rng = np.random.default_rng(seed)
        N, H, h, m, k = self.N, self.H, self.h, self.m, self.k
        lams = self.lams
        P = self.P
        tot = 0.0; ab = 0; ab_perm = 0
        for r in range(reps):
            alive = rng.random() < pi1
            pi = pi1; pis = np.full(N, pi1)
            prof = 0.0; abandoned = False
            for t in range(1, H + 1):
                gi = int(round(pi * (self.G - 1)))
                if policy == 'PM' or policy == 'PMP':
                    ys = self.ym[:, gi].copy()
                    if policy == 'PMP' and ys.sum() == 0 and self.pmp_probe[t - 1][gi] >= 0:
                        j = self.pmp_probe[t - 1][gi]
                        ys[j] = 1 + int(np.argmax((pi * m * self.Emin[j] - k * np.arange(ZMAX))[1:]))
                elif policy == 'OPT':
                    S = self.subsets[self.opt_pol[t - 1][gi]]
                    ys = np.zeros(N, int)
                    for j in S:
                        ys[j] = 1 + int(np.argmax((pi * m * self.Emin[j] - k * np.arange(ZMAX))[1:]))
                else:  # IM
                    ys = np.array([self.ym[i, int(round(pis[i] * (self.G - 1)))] for i in range(N)])
                D = rng.poisson(lams) if alive else np.zeros(N, int)
                z = np.minimum(D, ys)
                prof += m * z.sum() - k * ys.sum()
                stocked = ys > 0
                if alive and not stocked.any():
                    abandoned = True
                # pooled
                if (z > 0).any():
                    pi = 1 - h
                elif stocked.any():
                    L = lams[stocked].sum(); e = np.exp(-L)
                    pi = (1 - h) * pi * e / (pi * e + 1 - pi)
                else:
                    pi = (1 - h) * pi
                for i in range(N):
                    if z[i] > 0:
                        pis[i] = 1 - h
                    elif stocked[i]:
                        e = np.exp(-lams[i]); pis[i] = (1 - h) * pis[i] * e / (pis[i] * e + 1 - pis[i])
                    else:
                        pis[i] = (1 - h) * pis[i]
                if alive and rng.random() < h:
                    alive = False
            tot += prof; ab += abandoned
        return tot / reps, ab / reps
