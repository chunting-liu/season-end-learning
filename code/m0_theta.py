"""Exact check of the base model with persistent demand after the end (theta > 0).

Known store rates; after the end store i sells at rate theta*lambda_i. The belief that the season
is live is still a scalar sufficient statistic, but a sale no longer resets it and quantities above
one carry information. For N <= 2 stores and stock levels 0..YMAX we solve
  OPT : Bayes-optimal stock vector, backward induction on a belief grid,
  PM  : pooled myopic stock vector, exact policy evaluation on the same grid,
and estimate IM (isolated myopic beliefs) by Monte Carlo. Perishable stock; profit per period
m*sales - k*stock (m = p - s, k = c - s).
"""
import itertools, json, sys
import numpy as np
from scipy.stats import poisson

YMAX = 8
G = 401


def censored_pmf(mu, y):
    """P(min(D, y) = z) for z = 0..y, D ~ Poisson(mu)."""
    if y == 0:
        return np.array([1.0])
    p = poisson.pmf(np.arange(y), mu)
    return np.r_[p, max(0.0, 1.0 - p.sum())]


class M0Theta:
    def __init__(self, lams, theta, m, k, h, H):
        self.lams = np.asarray(lams, float); self.N = len(lams)
        self.theta, self.m, self.k, self.h, self.H = theta, m, k, h, H
        self.P = np.linspace(0, 1, G)
        self.acts = list(itertools.product(range(YMAX + 1), repeat=self.N))
        # per store and stock level: censored pmfs alive/dead, expected sales alive/dead
        self.ca = [[censored_pmf(l, y) for y in range(YMAX + 1)] for l in self.lams]
        self.cd = [[censored_pmf(theta * l, y) for y in range(YMAX + 1)] for l in self.lams]
        self.ea = [[float((self.ca[i][y] * np.arange(y + 1)).sum()) for y in range(YMAX + 1)] for i in range(self.N)]
        self.ed = [[float((self.cd[i][y] * np.arange(y + 1)).sum()) for y in range(YMAX + 1)] for i in range(self.N)]

    def reward(self, a):
        P = self.P
        return sum(self.m * (P * self.ea[i][y] + (1 - P) * self.ed[i][y]) - self.k * y for i, y in enumerate(a))

    def outcomes(self, a):
        """List of (likelihood alive, likelihood dead) over joint censored sales of the stocked stores."""
        la = np.array([1.0]); ld = np.array([1.0])
        for i, y in enumerate(a):
            la = np.outer(la, self.ca[i][y]).ravel(); ld = np.outer(ld, self.cd[i][y]).ravel()
        return la, ld

    def cont(self, V, a):
        P, h = self.P, self.h
        la, ld = self.outcomes(a)
        num = P[:, None] * la[None, :]; den = num + (1 - P[:, None]) * ld[None, :]
        post = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        return (den * np.interp((1 - h) * post, P, V)).sum(1)

    def myopic(self, pi):
        """Myopic stock of each store at belief pi (independent newsvendors under the mixture)."""
        ys = []
        for i in range(self.N):
            v = [self.m * (pi * self.ea[i][y] + (1 - pi) * self.ed[i][y]) - self.k * y for y in range(YMAX + 1)]
            ys.append(int(np.argmax(v)))
        return tuple(ys)

    def solve(self):
        H = self.H
        R = {a: self.reward(a) for a in self.acts}
        V = np.zeros(G); Vpm = np.zeros(G)
        pm_act = [self.myopic(p) for p in self.P]
        pm_groups = {}
        for g_, a in enumerate(pm_act):
            pm_groups.setdefault(a, []).append(g_)
        for t in range(H, 0, -1):
            V = np.max(np.array([R[a] + self.cont(V, a) for a in self.acts]), 0)
            new = np.zeros(G)
            for a, idx in pm_groups.items():
                new[idx] = (R[a] + self.cont(Vpm, a))[idx]
            Vpm = new
        self.V_opt, self.V_pm = float(np.interp(1.0, self.P, V)), float(np.interp(1.0, self.P, Vpm))
        return self.V_opt, self.V_pm

    def simulate_im(self, reps, seed):
        rng = np.random.default_rng(seed); tot = np.zeros(reps)
        for r in range(reps):
            alive = True; pis = np.ones(self.N); prof = 0.0
            for t in range(self.H):
                ys = [self.myopic(pis[i])[i] for i in range(self.N)]
                mu = self.lams * (1.0 if alive else self.theta)
                D = rng.poisson(mu); z = np.minimum(D, ys)
                prof += self.m * z.sum() - self.k * sum(ys)
                for i in range(self.N):
                    if ys[i] > 0:
                        la, ld = self.ca[i][ys[i]][z[i]], self.cd[i][ys[i]][z[i]]
                        num = pis[i] * la; den = num + (1 - pis[i]) * ld
                        pis[i] = (1 - self.h) * (num / den if den > 0 else 0.0)
                    else:
                        pis[i] = (1 - self.h) * pis[i]
                if alive and rng.random() < self.h:
                    alive = False
            tot[r] = prof
        return float(tot.mean()), float(tot.std(ddof=1) / np.sqrt(reps))


if __name__ == '__main__':
    out_json = sys.argv[1]
    rows = []
    cells = list(itertools.product([1, 2], [0.5, 1.0], [0.25, 0.40, 0.55], [0.03, 0.08]))
    for idx, (N, lbar, kr, h) in enumerate(cells):
        lams = [lbar] if N == 1 else [0.75 * lbar, 1.25 * lbar]
        for theta in (0.0, 0.05, 0.2):
            M = M0Theta(lams, theta, m=1.0, k=kr, h=h, H=30)
            vo, vp = M.solve()
            vi, se = M.simulate_im(2000, 7000 + idx) if N > 1 else (vp, 0.0)
            rows.append(dict(N=N, lbar=lbar, k_over_m=kr, h=h, theta=theta, V_opt=vo, V_pm=vp, V_im=vi, V_im_se=se))
        print(idx, len(cells), flush=True)
    import pandas as pd
    d = pd.DataFrame(rows); d = d[d.V_opt > 1e-9]
    d['gap_pm'] = 100 * (d.V_opt - d.V_pm) / d.V_opt; d['gap_im'] = 100 * (d.V_opt - d.V_im) / d.V_opt
    summ = {f'theta_{th}': dict(cells=int(len(g)), gap_pm=float(g.gap_pm.mean()), gap_im_N2=float(g[g.N == 2].gap_im.mean()),
                                gap_pm_N1=float(g[g.N == 1].gap_pm.mean()), gap_pm_N2=float(g[g.N == 2].gap_pm.mean()),
                                share_pm_opt=float((g.gap_pm < 1e-4).mean()))
            for th, g in d.groupby('theta')}
    json.dump(dict(summary=summ, rows=rows), open(out_json, 'w'), indent=1); print(json.dumps(summ, indent=1))
