"""Network learning of a shared season end under stock-censored sales.

Core objects
------------
* NetworkFilter: exact Bayesian filter over the change time tau (finite support
  1..H+1, tau = first period in which the season is over) and per-store demand
  rates on a finite grid (quadrature of a Gamma prior). Demand of store i in
  period t is Poisson(lambda_i * w_t * (1 if t < tau else theta)). Observations
  are censored sales: z = min(D, y); a period with y = 0 carries no information.
  Stores are coupled only through tau (theta and the hazard are known), so the
  posterior is stored as per-store log-likelihood matrices ll_i[u, k] over
  (tau = u, lambda = grid_k).
* Policies: pooled myopic (PM), isolated myopic (IM), end-ignorant Bayes (EI),
  TSB forecast + base stock, calendar stop, PM with a one-step value-of-
  information probe (PMP), and oracles.
* simulate_episode: runs a policy on a demand path (synthetic or realised) with
  perishable or carry-over inventory and returns profit and service metrics.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import gamma as gamma_dist, poisson
from scipy.special import gammaln

# ----------------------------------------------------------------------------
# rate quadrature


def gamma_grid(a: float, b: float, K: int = 15):
    """K-point quantile quadrature of Gamma(shape a, rate b): equal weights at
    mid-quantiles."""
    q = (np.arange(K) + 0.5) / K
    return gamma_dist.ppf(q, a, scale=1.0 / b), np.full(K, 1.0 / K)


def _pois_logpmf(z, mu):
    mu = np.maximum(mu, 1e-300)
    return z * np.log(mu) - mu - gammaln(z + 1)


def _pois_logsf_ge(y, mu):
    """log P(D >= y) for D ~ Poisson(mu)."""
    return np.log(np.maximum(poisson.sf(y - 1, mu), 1e-300))


# ----------------------------------------------------------------------------
# filter


class NetworkFilter:
    """Exact posterior over (tau, lambda_1..N) on a finite support.

    tau in {1, ..., H+1}; tau = H+1 means the season outlasts the horizon.
    prior_tau: pmf over 1..H+1. grids[i], wts[i]: rate grid and prior weights.
    w: known within-season intensity profile (length H), theta: post-end factor.
    pooled=False with store=j gives a filter that only uses store j's data
    (isolated learning).
    """

    def __init__(self, prior_tau, grids, wts, w, theta, ptheta=None):
        """theta: scalar (known decline) or array of grid values with prior ptheta."""
        self.H = len(w)
        self.prior_tau = np.asarray(prior_tau, float)
        assert len(self.prior_tau) == self.H + 1
        self.grids = [np.asarray(g, float) for g in grids]
        self.logw0 = [np.log(np.asarray(v, float)) for v in wts]
        self.w = np.asarray(w, float)
        self.thetas = np.atleast_1d(np.asarray(theta, float))
        J = len(self.thetas)
        self.ptheta = np.full(J, 1.0 / J) if ptheta is None else np.asarray(ptheta, float) / np.sum(ptheta)
        self.theta = float(self.thetas[0]) if J == 1 else None
        self.N = len(self.grids)
        self.ll = [np.zeros((self.H + 1, J, len(g))) for g in self.grids]
        self.t = 0
        self._cache = {}

    def update(self, i, t, y, z):
        """Store i, period t (1-based), stock y, sales z (z <= y)."""
        if y <= 0:
            return
        self._cache = {}
        g = self.grids[i]
        mu_alive = g * self.w[t - 1]
        if z < y:
            la = _pois_logpmf(z, mu_alive)
        else:
            la = _pois_logsf_ge(y, mu_alive)
        ld = np.empty((len(self.thetas), len(g)))
        for j, th in enumerate(self.thetas):
            mu_dead = th * mu_alive
            if th > 0:
                ld[j] = _pois_logpmf(z, mu_dead) if z < y else _pois_logsf_ge(y, mu_dead)
            else:
                ld[j] = (0.0 if z == 0 else -np.inf) if z < y else -np.inf
        u = np.arange(1, self.H + 2)
        alive_rows = u > t
        self.ll[i][alive_rows] += la[None, :]
        self.ll[i][~alive_rows] += ld[None, :, :]

    def _store_marg(self, i):
        """log sum_k w_k exp(ll_i[u,j,k]) -> (H+1, J)."""
        key = ('m', i)
        if key not in self._cache:
            self._cache[key] = self._store_marg_raw(i)
        return self._cache[key]

    def _store_marg_raw(self, i):
        A = self.ll[i] + self.logw0[i][None, None, :]
        mx = A.max(2, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        return mx[:, :, 0] + np.log(np.exp(A - mx).sum(2))

    def joint_post(self, stores=None):
        """Posterior over (tau, theta): (H+1, J). Cached until the next informative update."""
        key = ('j', None if stores is None else tuple(stores))
        if key not in self._cache:
            self._cache[key] = self._joint_post_raw(stores)
        return self._cache[key]

    def _joint_post_raw(self, stores=None):
        stores = range(self.N) if stores is None else stores
        lp = np.log(np.maximum(self.prior_tau, 1e-300))[:, None] + np.log(self.ptheta)[None, :]
        for i in stores:
            lp = lp + self._store_marg(i)
        lp -= lp.max()
        p = np.exp(lp)
        return p / p.sum()

    def tau_post(self, stores=None):
        return self.joint_post(stores).sum(1)

    def alive_prob(self, t, stores=None):
        """P(season on in period t | data up to t-1) = P(tau > t)."""
        p = self.tau_post(stores)
        return p[t:].sum()

    def _rate_post(self, i):
        """Posterior weights over store i's rate grid given (tau, theta): (H+1, J, K)."""
        key = ('k', i)
        if key not in self._cache:
            A = self.ll[i] + self.logw0[i][None, None, :]
            mx = A.max(2, keepdims=True); mx = np.where(np.isfinite(mx), mx, 0.0)
            pk = np.exp(A - mx); pk /= np.maximum(pk.sum(2, keepdims=True), 1e-300)
            self._cache[key] = pk
        return self._cache[key]

    def predictive(self, i, t, stores=None, zmax=None):
        """Predictive pmf of D_it given data (pooled over `stores` for tau, theta)."""
        pj = self.joint_post(stores)                     # (H+1, J)
        pk = self._rate_post(i)
        alive = np.arange(1, self.H + 2) > t
        g = self.grids[i] * self.w[t - 1]
        if zmax is None:
            zmax = int(g.max() * 2 + 10 * np.sqrt(g.max() + 1) + 30)
        zs = np.arange(zmax + 1)
        # weights over rate grid in the alive branch, and over (theta, rate) in the dead branch
        wa = np.einsum('uj,ujk->k', pj[alive], pk[alive]) if alive.any() else np.zeros(len(g))
        pmf = (wa[:, None] * poisson.pmf(zs[None, :], g[:, None])).sum(0)
        if (~alive).any():
            wd = np.einsum('uj,ujk->jk', pj[~alive], pk[~alive])   # (J, K)
            for j, th in enumerate(self.thetas):
                if th > 0:
                    pmf += (wd[j][:, None] * poisson.pmf(zs[None, :], th * g[:, None])).sum(0)
                else:
                    pmf[0] += wd[j].sum()
        return pmf / pmf.sum()


    def period_moments(self, i, t, stores=None):
        """Mean and variance of store i's demand in period t (predictive mixture)."""
        pj = self.joint_post(stores)
        pk = self._rate_post(i)
        wjk = pj[:, :, None] * pk
        alive = (np.arange(1, self.H + 2) > t)[:, None, None]
        M = self.grids[i][None, None, :] * self.w[t - 1] * np.where(alive, 1.0, self.thetas[None, :, None])
        m1 = (wjk * M).sum()
        var = m1 + (wjk * M ** 2).sum() - m1 ** 2
        return m1, max(var, m1)

    def remaining_moments(self, i, t, stores=None):
        """Mean and variance of store i's total demand over periods t..H (predictive)."""
        pj = self.joint_post(stores)
        pk = self._rate_post(i)
        wjk = pj[:, :, None] * pk                                  # (H+1, J, K)
        u = np.arange(1, self.H + 2)
        on = np.clip(np.minimum(u - 1, self.H) - t + 1, 0, None)    # alive periods in t..H
        off = (self.H - t + 1) - on
        wsum_on = np.array([self.w[t - 1:t - 1 + n].sum() if n > 0 else 0.0 for n in on])
        wsum_all = self.w[t - 1:].sum()
        M = self.grids[i][None, None, :] * (wsum_on[:, None, None] + self.thetas[None, :, None] * (wsum_all - wsum_on)[:, None, None])
        m1 = (wjk * M).sum()
        var = m1 + (wjk * M ** 2).sum() - m1 ** 2
        return m1, max(var, m1)


# ----------------------------------------------------------------------------
# newsvendor helpers


def newsvendor_level(pmf, cu, co, force_min=0):
    """Smallest y maximising cu*E[min(D,y)] - co*E[(y-D)^+]  (critical fractile)."""
    cr = cu / (cu + co)
    cdf = np.cumsum(pmf)
    y = int(np.searchsorted(cdf, cr - 1e-12))  # smallest y with F(y) >= cr
    # exact ties: if F(y-1) == cr exactly, smaller y also optimal; searchsorted handles >=
    return max(y, force_min)


# ----------------------------------------------------------------------------
# episode simulation


def simulate_episode(demand, policy, econ, filt_args, rates_true=None, tau_true=None,
                     carry=False, lead=0, tsb_alpha=(0.2, 0.1), calendar_stop=None,
                     probe=False, rng=None, lead_aware=False, tsb_censor=False, tsb_floor=0, record_stock=False, tsb_mult=1.0):
    """Run one episode.

    demand: array (N, H) of realised demands (integers) used to generate sales.
    policy: 'PM','IM','EI','TSB','CAL','ORACLE','PMP'
    econ: dict p, c, s, hc (holding per unit-period, carry model only)
    filt_args: dict prior_tau, grids, wts, w, theta (for Bayesian policies)
    carry: False = perishable each period (salvage at s each period);
           True  = carry-over inventory, salvage s at end of horizon.
    lead: replenishment lead time in periods (carry model only).
    tsb_mult: multiplier applied to the TSB forecast before the base-stock rule (a tuned bias
           correction or safety factor); 1 leaves TSB unchanged.
    tsb_floor: minimum stock TSB keeps on every shelf in every period (a presentation minimum),
           so that it can never stop observing demand.
    tsb_censor: if True, TSB treats sales as censored: no update in a period without stock,
           and in a stock-out period the size estimate moves only upward (towards the sales)
           while the occurrence estimate moves towards one.
    lead_aware: if True (carry model with lead > 0), the base-stock targets of the Bayesian
           policies and TSB cover the demand of periods t..t+lead (the protection interval)
           instead of period t only.
    Returns dict with profit, sales, lost, salvaged, orders.
    """
    p, c, s = econ['p'], econ['c'], econ['s']
    hc = econ.get('hc', 0.0)
    N, H = demand.shape
    f = NetworkFilter(**filt_args) if policy in ('PM', 'IM', 'EI', 'PMP', 'CAL') else None
    if policy == 'EI':  # end-ignorant: season never ends
        pt = np.zeros(H + 1); pt[-1] = 1.0
        f = NetworkFilter(pt, filt_args['grids'], filt_args['wts'], filt_args['w'], filt_args['theta'], filt_args.get('ptheta'))
    inv = np.zeros(N)
    pipeline = [np.zeros(N) for _ in range(lead)]
    profit = 0.0; sales_tot = 0.0; lost_tot = 0.0; salv = 0.0; ordered = 0.0
    stock_hist = []
    # TSB state
    # TSB starts from the same prior information as the Bayesian policies (prior mean rate),
    # never from realised demand of the evaluation season
    tsb_p = np.full(N, 1.0)
    # TSB smooths the deseasonalised level (sales divided by the known within-season profile w)
    wv = np.asarray(filt_args['w'], float)
    tsb_z = np.array([float(np.mean(g)) for g in filt_args['grids']]) if policy == 'TSB' else None
    for t in range(1, H + 1):
        # --- decide target stock levels
        target = np.zeros(N, int)
        if policy == 'ORACLE':
            tt, th_t = tau_true if isinstance(tau_true, tuple) else (tau_true, float(np.atleast_1d(filt_args['theta'])[0]))
            alive = t < tt
            for i in range(N):
                mu = rates_true[i] * filt_args['w'][t - 1] * (1.0 if alive else th_t)
                pmf = poisson.pmf(np.arange(int(mu * 2 + 10 * np.sqrt(mu + 1) + 30)), mu)
                cap = None
                if carry:
                    on = max(0, min(tt - 1, H) - t + 1); off = H - t + 1 - on
                    rem = rates_true[i] * (on + th_t * off)
                    cap = int(poisson.ppf((p - c) / (p - s), rem)) if rem > 0 else 0
                target[i] = _myopic_target(pmf, econ, carry, cap=cap)
        elif policy == 'TSB':
            for i in range(N):
                wsum = wv[t - 1:min(t + lead, H)].sum() if (lead_aware and carry) else wv[t - 1]
                mean = tsb_p[i] * tsb_z[i] * wsum * tsb_mult
                pmf = poisson.pmf(np.arange(int(mean * 2 + 10 * np.sqrt(mean + 1) + 30)), mean)
                cap = int(poisson.ppf((p - c) / (p - s), mean / wv[t - 1] * wv[t - 1:].sum())) if carry else None
                fl = tsb_floor[t - 1] if hasattr(tsb_floor, '__len__') else tsb_floor
                target[i] = max(_myopic_target(pmf, econ, carry, cap=cap), fl)
        elif policy == 'CAL':
            stop = calendar_stop
            for i in range(N):
                if t >= stop:
                    target[i] = 0
                else:
                    pmf = _rate_only_predictive(f, i, t)
                    cap = None
                    if carry:
                        lam_hat = float((pmf * np.arange(len(pmf))).sum())
                        cap = int(poisson.ppf((p - c) / (p - s), lam_hat * (stop - t))) if stop > t else 0
                    target[i] = _myopic_target(pmf, econ, carry, cap=cap)
        else:
            for i in range(N):
                st = None if policy in ('PM', 'EI', 'PMP') else [i]
                if carry:
                    m1, v1 = f.period_moments(i, t, stores=st)
                    if lead_aware and lead > 0:
                        for s_ in range(t + 1, min(t + lead, H) + 1):
                            ma, va = f.period_moments(i, s_, stores=st); m1 += ma; v1 += va
                    y1 = nb_quantile(m1, v1, (p - c) / (p - c + max(hc, 1e-9)))
                    target[i] = min(y1, season_cap(*f.remaining_moments(i, t, stores=st), econ))
                else:
                    pmf = f.predictive(i, t, stores=st)
                    target[i] = _myopic_target(pmf, econ, carry)
            if policy == 'PMP' and probe:
                target = _probe(f, target, t, econ, carry)
        # --- order (carry: up to target incl. pipeline; perishable: target)
        if carry:
            pos = inv + sum(pipeline)
            q = np.maximum(target - pos, 0)
            if lead > 0:
                pipeline.append(q.astype(float)); arriving = pipeline.pop(0)
            else:
                arriving = q
            inv = inv + arriving
        else:
            q = target.astype(float); inv = q.copy()
        ordered += q.sum(); profit -= c * q.sum()
        # --- demand and sales
        D = demand[:, t - 1]
        z = np.minimum(D, inv).astype(int)
        sales_tot += z.sum(); lost_tot += (D - z).sum(); profit += p * z.sum()
        stock_before = inv.copy()
        if record_stock:
            stock_hist.append(stock_before.copy())
        inv = inv - z
        # --- learning
        if f is not None:
            for i in range(N):
                f.update(i, t, int(stock_before[i]), int(z[i]))
        if policy == 'TSB':
            a_z, a_p = tsb_alpha
            for i in range(N):
                obs = z[i]
                if tsb_censor and stock_before[i] <= 0:
                    continue
                if tsb_censor and obs >= stock_before[i]:
                    tsb_p[i] += a_p * (1 - tsb_p[i])
                    tsb_z[i] = max(tsb_z[i], tsb_z[i] + a_z * (obs / wv[t - 1] - tsb_z[i]))
                    continue
                if obs > 0:
                    tsb_p[i] += a_p * (1 - tsb_p[i]); tsb_z[i] += a_z * (obs / wv[t - 1] - tsb_z[i])
                else:
                    tsb_p[i] += a_p * (0 - tsb_p[i])
        # --- end of period
        if carry:
            profit -= hc * inv.sum()
        else:
            salv += inv.sum(); profit += s * inv.sum(); inv[:] = 0
    if carry:
        left = inv.sum() + sum(x.sum() for x in pipeline)
        salv += left; profit += s * left
    out = dict(profit=profit, sales=sales_tot, lost=lost_tot, salvaged=salv, ordered=ordered,
               demand=float(demand.sum()))
    if record_stock:
        out['stock'] = np.array(stock_hist).T
    return out


def _rate_only_predictive(f, i, t):
    """Predictive assuming the season is on (used by the calendar rule)."""
    A = f.ll[i][:, 0, :] + f.logw0[i]
    row = A[-1]  # tau = H+1: alive throughout
    pk = np.exp(row - row.max()); pk /= pk.sum()
    g = f.grids[i] * f.w[t - 1]
    zs = np.arange(int(g.max() * 2 + 10 * np.sqrt(g.max() + 1) + 30))
    pmf = (pk[:, None] * poisson.pmf(zs[None, :], g[:, None])).sum(0)
    return pmf / pmf.sum()


def nb_quantile(mean, var, q):
    from scipy.stats import nbinom
    if mean <= 1e-9:
        return 0
    if var <= mean * 1.0001:
        return int(poisson.ppf(q, mean))
    r = mean ** 2 / (var - mean)
    return int(nbinom.ppf(q, r, r / (r + mean)))


def season_cap(mean, var, econ):
    """Critical fractile (p-c)/(p-s) of remaining-season demand (negative binomial fit)."""
    from scipy.stats import nbinom
    p, c, s = econ['p'], econ['c'], econ['s']
    cr = (p - c) / (p - s)
    if mean <= 1e-9:
        return 0
    if var <= mean * 1.0001:
        return int(poisson.ppf(cr, mean))
    r = mean ** 2 / (var - mean); q = r / (r + mean)
    return int(nbinom.ppf(cr, r, q))


def _myopic_target(pmf, econ, carry, alive_next=None, alive_next_prob=None, cap=None):
    p, c, s = econ['p'], econ['c'], econ['s']
    hc = econ.get('hc', 0.0)
    if not carry:
        return newsvendor_level(pmf, p - c, c - s)
    # carry-over: a leftover unit is worth c next period if the season is on, s otherwise
    if alive_next_prob is None:
        alive_next_prob = 1.0 if alive_next else 0.0
    # carry-over: a leftover is carried at holding cost; the season cap limits stock to
    # the critical fractile of demand over the rest of the horizon (unsold units are salvaged)
    y1 = newsvendor_level(pmf, p - c, max(hc, 1e-9))
    return y1 if cap is None else min(y1, cap)


def _probe(f, target, t, econ, carry):
    """One-step value-of-information probe (PMP).

    If the pooled myopic policy stocks no store, compute for each store j the
    expected gain of stocking one unit for one period: immediate expected profit
    of the unit plus the value of the information it buys, approximated by
    P(sale) * (value of resuming myopic stocking under a season known to be on)
    restricted to the remaining horizon, and stock the best store if positive.
    """
    if target.sum() > 0:
        return target
    p, c, s = econ['p'], econ['c'], econ['s']
    H = f.H
    pi = f.alive_prob(t)
    if pi <= 0:
        return target
    best, best_val = None, 0.0
    # value of a live season per period under myopic stocking (posterior-mean rates)
    live_val = 0.0
    for i in range(f.N):
        A = f.ll[i][:, 0, :] + f.logw0[i]
        row = A[-1]; pk = np.exp(row - row.max()); pk /= pk.sum()
        lam = (pk * f.grids[i]).sum() * f.w[min(t, H - 1)]
        pmf = poisson.pmf(np.arange(400), lam)
        y = newsvendor_level(pmf, p - c, c - s)
        live_val += (p - s) * np.sum(np.minimum(np.arange(400), y) * pmf) - (c - s) * y
    # expected remaining live periods given on now (geometric under the prior hazard)
    ptau = f.tau_post(); rem = 0.0
    alive_mass = ptau[t:].sum()
    if alive_mass > 0:
        u = np.arange(1, H + 2)
        rem = (ptau[t:] * np.minimum(u[t:] - t - 1, H - t)).sum() / alive_mass
    W = live_val * rem
    for j in range(f.N):
        A = f.ll[j][:, 0, :] + f.logw0[j]
        row = A[-1]; pk = np.exp(row - row.max()); pk /= pk.sum()
        lam = (pk * f.grids[j]).sum() * f.w[t - 1]
        psale = pi * (1 - np.exp(-lam))
        imm = (p - s) * psale - (c - s)
        val = imm + psale * W
        if val > best_val:
            best, best_val = j, val
    if best is not None:
        target = target.copy(); target[best] = max(target[best], 1)
    return target
