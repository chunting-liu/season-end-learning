import os
"""Single source of the numbers and tables quoted in the study (from recorded run outputs)."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = 'results/'
P = chr(92) + '%'   # LaTeX percent sign
out_json = sys.argv[1]
S = {}

# ---------------- E1 exact test bed ----------------
d = pd.read_csv(R + 'e1_addon_cells.csv')   # 198 distinct cells (E1 values + per-store counters)
S['e1_cells'] = int(len(d))
d = d[d.V_opt > 1e-9].copy()
S['e1_profitable_cells'] = int(len(d))
io = pd.read_csv(R + 'e1_isoopt_cells.csv')[['N', 'lbar', 'het', 'k_over_m', 'h', 'V_imopt']]
d = d.merge(io, on=['N', 'lbar', 'het', 'k_over_m', 'h'], how='left')
for p in ['pm', 'pmp', 'im', 'imopt']:
    d['g_' + p] = 100 * (d.V_opt - d['V_' + p]) / d.V_opt
S['e1_gap_pm'] = round(d.g_pm.mean(), 1)
S['e1_gap_pmp'] = round(d.g_pmp.mean(), 1)
S['e1_gap_im'] = round(d.g_im.mean(), 1)
S['e1_share_pm_opt'] = round(100 * (d.g_pm < 1e-4).mean(), 1)
S['e1_share_pmp_1pct'] = round(100 * (d.g_pmp < 1).mean(), 1)
S['e1_share_pmp_opt'] = round(100 * (d.g_pmp < 1e-4).mean(), 1)
S['e1_max_gap_pmp'] = round(d.g_pmp.max(), 1)
hi = d[d.stocked_rate > 6]
S['e1_cells_rate_gt6'] = int(len(hi))
S['e1_share_pm_opt_rate_gt6'] = round(100 * (hi.g_pm < 1e-4).mean(), 1)
mid = d[(d.stocked_rate > 3) & (d.stocked_rate <= 6)]
S['e1_gap_pm_rate_3_6'] = round(mid.g_pm.mean(), 1)
lo = d[d.stocked_rate <= 3]
S['e1_gap_pm_rate_le3'] = round(lo.g_pm.mean(), 1)
S['e1_gap_im_rate_gt6'] = round(hi.g_im.mean(), 1)
S['e1_max_gap_pm_rate_gt6'] = round(hi.g_pm.max(), 2)
S['e1_mean_gap_pm_rate_gt6'] = round(hi.g_pm.mean(), 3)
S['e1_max_sec_opt'] = round(d.sec_opt.max(), 2)
rows = []
for N, g in d.groupby('N'):
    rows.append(dict(N=int(N), cells=len(g), pm=g.g_pm.mean(), pmp=g.g_pmp.mean(), im=g.g_im.mean(), imopt=g.g_imopt.mean(),
                     pmopt=100 * (g.g_pm < 1e-4).mean(), ab_pm=g.storeab_pm.mean(), ab_im=g.storeab_im.mean(),
                     un_pm=100 * g.unst_pm.mean(), un_im=100 * g.unst_im.mean(), sec=g.sec_opt.mean()))
    S[f'e1_N{int(N)}_gap_pm'] = round(g.g_pm.mean(), 1)
    S[f'e1_N{int(N)}_gap_im'] = round(g.g_im.mean(), 1)
    S[f'e1_N{int(N)}_gap_pmp'] = round(g.g_pmp.mean(), 1)
    S[f'e1_N{int(N)}_ab_pm'] = round(g.storeab_pm.mean(), 2)
    S[f'e1_N{int(N)}_ab_im'] = round(g.storeab_im.mean(), 2)
    S[f'e1_N{int(N)}_unst_pm'] = round(100 * g.unst_pm.mean(), 1)
    S[f'e1_N{int(N)}_unst_im'] = round(100 * g.unst_im.mean(), 1)
for col in ['k_over_m', 'h', 'het', 'lbar']:
    for val, g in d.groupby(col):
        tag = str(val).replace('.', 'p')
        S[f'e1_by_{col}_{tag}_gap_pm'] = round(g.g_pm.mean(), 1)
        S[f'e1_by_{col}_{tag}_gap_pmp'] = round(g.g_pmp.mean(), 1)
        S[f'e1_by_{col}_{tag}_gap_im'] = round(g.g_im.mean(), 1)
T = pd.DataFrame(rows)
S['e1_gap_im_se_mean_pts'] = round(100 * float(np.sqrt(((d.V_im_se / d.V_opt) ** 2).sum()) / len(d)), 2)
S['e1_ab_pm_all'] = round(d.storeab_pm.mean(), 2); S['e1_ab_im_all'] = round(d.storeab_im.mean(), 2)
S['e1_unst_pm_all'] = round(100 * d.unst_pm.mean(), 1); S['e1_unst_im_all'] = round(100 * d.unst_im.mean(), 1)
hz = json.load(open(R + 'e1_addon_summary.json'))
for H, v in list(hz['horizon'].items()) + [('30', hz['horizon_H30_same_cells'])]:
    S[f'e1_H{H}_gap_pm'] = round(100 * v['gap_pm'], 1); S[f'e1_H{H}_gap_pmp'] = round(100 * v['gap_pmp'], 1)
    S[f'e1_H{H}_gap_im'] = round(100 * v['gap_im'], 1); S[f'e1_H{H}_cells'] = v['profitable']
S['e1_trivial_cells'] = hz['trivial_cells']
# table (tables/e1_by_N.tex) is written only by r1_exact_summary.py from the exact evaluation .

# ---------------- E6 daily calibrated perishable (genuine daily time scale) ----------------
from scipy.stats import spearmanr
POL6 = ['PM', 'PMP', 'IM', 'EI', 'TSB', 'TSBT', 'CAL', 'CALT']
TAB6 = ['PM', 'PMP', 'IM', 'EI', 'TSBT', 'CALT']
BLOCKS = [('perish', 'Calibrated'), ('perish_end', 'End 21 days later'), ('perish_disp', 'Dispersed rates')]
pt = {}
for v, _ in BLOCKS:
    e = pd.read_csv(R + f'e8_daily_{v}.csv')
    S[f'e6_{v}_itemseasons'] = int(e[['item', 'year']].drop_duplicates().shape[0])
    for N, g in e.groupby('N'):
        P = g.pivot_table(index=['item', 'year', 'rep'], columns='policy', values='profit')
        rel = 100 * P.sum() / P['ORACLE'].sum()
        for pol in POL6:
            S[f'e6_{v}_N{N}_{pol}'] = round(rel[pol], 1); pt[(v, N, pol)] = rel[pol]
        Q = P.groupby(level=[0, 1]).mean()          # average the two replicates within an item-season
        rng6 = np.random.default_rng(11)
        for b_ in ['IM', 'PMP', 'EI', 'TSBT', 'CALT']:
            dd = (100 * (Q.PM - Q[b_]) / Q.ORACLE)[Q.ORACLE > 0]
            bs = [np.median(rng6.choice(dd.values, len(dd))) for _ in range(2000)]
            S[f'e6_{v}_N{N}_pm_minus_{b_}_median_pts'] = [round(float(dd.median()), 2), round(float(np.quantile(bs, 0.025)), 2), round(float(np.quantile(bs, 0.975)), 2)]
            S[f'e6_{v}_N{N}_pm_minus_{b_}_mean_pts'] = round(float(dd.mean()), 2)
            x = Q.PM - Q[b_]
            S[f'e6_{v}_N{N}_pm_vs_{b_}_p'] = float(f"{wilcoxon(x).pvalue:.1e}") if (x != 0).any() else None
        g2 = g.groupby('policy')[['salvaged', 'ordered', 'lost', 'demand']].sum()
        for pol in ['PM', 'IM']:
            S[f'e6_{v}_N{N}_waste_{pol}'] = round(100 * g2.loc[pol, 'salvaged'] / max(g2.loc[pol, 'ordered'], 1), 1)
            S[f'e6_{v}_N{N}_lost_{pol}'] = round(100 * g2.loc[pol, 'lost'] / max(g2.loc[pol, 'demand'], 1), 1)
# table (tables/e6_daily_perishable.tex) is written once, in the block below (with TSB-M*).

for v, _ in BLOCKS:
    ps = [(N, S[f'e6_{v}_N{N}_pm_vs_IM_p']) for N in [2, 5, 10]]
    order = sorted(ps, key=lambda x: x[1]); m_ = len(order); run_max = 0.0
    for r_, (N, pv) in enumerate(order):
        run_max = max(run_max, min(1.0, (m_ - r_) * pv)); S[f'e6_{v}_N{N}_pm_vs_IM_p_holm'] = float(f"{run_max:.1e}")
iso = json.load(open(R + 'e1_isoopt_summary.json'))
for k_ in ('pm', 'pmp', 'im', 'imopt'):
    for m_ in ('mean', 'median', 'value_weighted', 'max'):
        S[f'e1_{k_}_{m_}'] = round(iso[k_][m_], 1)
for n_, v_ in iso['by_N_imopt'].items():
    S[f'e1_N{n_}_gap_imopt'] = round(v_, 1)
th = json.load(open(R + 'e7_m0_theta.json'))['summary']
for k_, v_ in th.items():
    tag = k_.replace('theta_', '').replace('.', 'p')
    S[f'e7_theta{tag}_gap_pm'] = round(v_['gap_pm'], 1); S[f'e7_theta{tag}_gap_im_N2'] = round(v_['gap_im_N2'], 1); S[f'e7_theta{tag}_cells'] = v_['cells']; S[f'e7_theta{tag}_gap_pm_N2'] = round(v_['gap_pm_N2'], 1)
fx = json.load(open(R + 'frn_exit_profile.json'))
S['frn_exit_products'] = fx['n_products']; S['frn_exit_median_spread'] = fx['median_end_spread_days']
S['frn_exit_median_final_over_peak_pct'] = round(100 * fx['median_final_over_peak'], 1); S['frn_exit_share_ge05_pct'] = round(100 * fx['share_final_over_peak_ge05'], 1)
CERTF = R + ('r1/certificate_m5.json' if os.path.exists(R + 'r1/certificate_m5.json') else 'certificate_m5.json')   # purged fits
cert = json.load(open(CERTF))['summary']
cert_rows = json.load(open(CERTF))['rows']
for g in ('weekly', 'daily'):
    rr = [x for x in cert_rows if x['gran'] == g and x['hazard_mult'] == 1.0]
    S[f'cert_{g}_share_b_trivial'] = round(100 * sum(x['b'] and x['trivial'] for x in rr) / len(rr), 1)
for g in ('weekly', 'daily'):
    S[f'cert_{g}_share_a'] = round(100 * cert[g]['share_a'], 1); S[f'cert_{g}_share_b'] = round(100 * cert[g]['share_b'], 1)
    S[f'cert_{g}_share_trivial'] = round(100 * cert[g]['share_trivial'], 1); S[f'cert_{g}_share_b_nontrivial'] = round(100 * cert[g]['share_b_nontrivial'], 1)
    for m_ in ('0.75', '1.25'):
        S[f'cert_{g}_h{m_.replace(".", "p")}_share_b'] = round(100 * cert[f'{g}_h{m_}']['share_b'], 1)

# ---------------- E3 M5 weekly replay (tuned baselines) and E5 daily replay ----------------
rng = np.random.default_rng(7)
POL3 = ['PM', 'IM', 'EI', 'TSB', 'TSBT', 'CAL', 'CALT']
rp = {}
def boot_median(x, B=2000):
    x = np.asarray(x); m = [np.median(rng.choice(x, len(x))) for _ in range(B)]
    return float(np.median(x)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
for econ, fn in [('base', 'e3v3_replay_base'), ('lowmargin', 'e3v3_replay_lowmargin'), ('highmargin', 'e3v3_replay_highmargin'),
                 ('nosalvage', 'e3v3_replay_nosalvage'), ('lead1', 'e3v3_replay_lead1'), ('lead1aware', 'e3v3_replay_lead1aware'),
                 ('daily', 'e5_daily_replay'), ('dailyperish', 'e5_daily_replay_perish')]:
    _p = lambda f_: R + 'r1/' + f_ + '_purged.csv' if os.path.exists(R + 'r1/' + f_ + '_purged.csv') else R + f_ + '.csv'   # chronological purge
    e = pd.read_csv(_p(fn)); S[f'e3_{econ}_purged'] = _p(fn).endswith('_purged.csv')
    tsbc = {'daily': 'e9_daily_replay_tsbc', 'dailyperish': None}.get(econ, f'e9_replay_tsbc_{econ}')
    if tsbc:   # censoring-aware TSB replaces the first-round TSB rows
        e = pd.concat([e[~e.policy.isin(['TSB', 'TSBT'])], pd.read_csv(_p(tsbc))], ignore_index=True)
    e = e[e.perfect_info > 0]
    P = e.pivot_table(index=['item', 'year'], columns='policy', values='profit')
    PI = e[e.policy == 'PM'].set_index(['item', 'year']).perfect_info
    rel = 100 * P.sum() / PI.sum()
    unw = 100 * P.div(PI, axis=0).median()   # median item-season share (unweighted check)
    for pol in POL3:
        S[f'e3_{econ}_{pol}'] = round(rel[pol], 1); rp[(econ, pol)] = rel[pol]
        S[f'e3_{econ}_{pol}_median_share'] = round(unw[pol], 1)
    for b_ in ['IM', 'EI', 'TSB', 'TSBT', 'CAL', 'CALT']:
        x = P.PM - P[b_]
        S[f'e3_{econ}_pm_vs_{b_}_p'] = float(f"{wilcoxon(x).pvalue:.1e}") if (x != 0).any() else None
    for b_ in ['IM', 'EI']:
        md, lo_, hi_ = boot_median(100 * (P.PM - P[b_]) / PI)
        S[f'e3_{econ}_pm_minus_{b_}_median_pts'] = [round(md, 2), round(lo_, 2), round(hi_, 2)]
    # item-clustered bootstrap of the mean paired difference in points of perfect-information profit
    rngc = np.random.default_rng(17)
    items_ = P.index.get_level_values(0).unique().values
    for b_ in ['IM', 'EI', 'TSBT', 'CALT']:
        d_ = (100 * (P.PM - P[b_]) / PI).rename('d').reset_index()
        grp = d_.groupby('item').d
        sums, cnts = grp.sum(), grp.count()
        bs_ = []
        for _ in range(2000):
            pick = rngc.choice(items_, len(items_))
            bs_.append(sums.loc[pick].sum() / cnts.loc[pick].sum())
        S[f'e3_{econ}_pm_minus_{b_}_mean_pts_ci'] = [round(float(d_.d.mean()), 2), round(float(np.quantile(bs_, 0.025)), 2), round(float(np.quantile(bs_, 0.975)), 2)]
        ds_ = pd.DataFrame({'diff': P.PM - P[b_], 'pi': PI}).groupby(level=0)[['diff', 'pi']].sum()
        bs2 = [100 * ds_['diff'].loc[pk].sum() / ds_['pi'].loc[pk].sum() for pk in (rngc.choice(items_, len(items_)) for _ in range(2000))]
        S[f'e3_{econ}_pm_minus_{b_}_sum_ci'] = [round(float(100 * ds_['diff'].sum() / ds_['pi'].sum()), 2), round(float(np.quantile(bs2, 0.025)), 2), round(float(np.quantile(bs2, 0.975)), 2)]
    S[f'e3_{econ}_n'] = int(len(P)); S[f'e3_{econ}_items'] = int(e.item.nunique())
    g = e.groupby('policy')[['salvaged', 'sales', 'lost', 'demand', 'ordered']].sum()
    for pol in POL3:
        S[f'e3_{econ}_waste_{pol}'] = round(100 * g.loc[pol, 'salvaged'] / g.loc[pol, 'ordered'], 1)
        S[f'e3_{econ}_lost_{pol}'] = round(100 * g.loc[pol, 'lost'] / g.loc[pol, 'demand'], 1)
    if econ in ('daily', 'dailyperish'):
        pre = 'e5' if econ == 'daily' else 'e5p'
        L = e[e.policy == 'PM'].set_index(['item', 'year']).Lambda_plus_all
        diff = 100 * (P.PM - P.IM) / PI
        rho = spearmanr(L.loc[diff.index], diff)
        S[pre + '_spearman_rho'] = round(float(rho.correlation), 3); S[pre + '_spearman_p'] = float(f"{rho.pvalue:.1e}")
        S[pre + '_median_Lambda_plus'] = round(float(L.median()), 1)
        S[pre + '_share_Lambda_le6'] = round(100 * float((L <= 6).mean()), 1)
        bins = [(0, 3), (3, 6), (6, 15), (15, 1e9)]
        for lo_, hi_ in bins:
            m = (L.loc[diff.index] > lo_) & (L.loc[diff.index] <= hi_)
            tag = f'{lo_}_{int(hi_) if hi_ < 1e9 else "inf"}'
            S[f'{pre}_bin_{tag}_n'] = int(m.sum())
            S[f'{pre}_bin_{tag}_pm_minus_im'] = round(float(diff[m].mean()), 2) if m.any() else None
            S[f'{pre}_bin_{tag}_p'] = float(f"{wilcoxon(diff[m]).pvalue:.1e}") if m.sum() > 5 and (diff[m] != 0).any() else None
        pd.DataFrame(dict(Lambda_plus=L.loc[diff.index], pm_minus_im=diff)).to_csv(R + f'{pre}_lambda_vs_diff.csv')
with open('tables/e3_replay.tex', 'w') as f:
    f.write('\\begin{table}[t!]\n\\centering\\small\n\\caption{Replay of realized demand on M5 seasonal items (test seasons 2014--2015, ten stores): realized profit as a percentage of the perfect-information profit, summed over item-seasons. TSB$^*$ and Calendar$^*$ are tuned on the item\'s earlier seasons. Lead-aware: base-stock targets cover the lead time plus one period.}\\label{tab:e3}\n')
    f.write('\\begin{tabularx}{\\textwidth}{@{}lRRRRRRR@{}}\n\\toprule\nSetting & PM & IM & End-ign. & TSB & TSB$^*$ & Cal. & Cal.$^*$\\\\\n\\midrule\n')
    for econ, lab in [('base', 'Weekly, base ($c=0.6$, $s=0.2$)'), ('lowmargin', 'Weekly, low margin ($c=0.7$)'), ('highmargin', 'Weekly, high margin ($c=0.5$)'),
                      ('nosalvage', 'Weekly, no salvage ($s=0$)'), ('lead1', 'Weekly, lead time one week'), ('lead1aware', 'Weekly, lead time, lead-aware'),
                      ('daily', 'Daily, base')]:
        vals = ' & '.join(f"{rp[(econ, p_)]:.1f}" for p_ in POL3)
        f.write(f"{lab} & {vals}\\\\\n")
    f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n')

# ---------------- diagnostics ----------------
S['e3_base_pm_minus_cal_points'] = round(rp[('base', 'PM')] - rp[('base', 'CAL')], 1)
S['e3_base_pm_minus_calt_points'] = round(rp[('base', 'PM')] - rp[('base', 'CALT')], 1)
S['e3_base_spread_pm_im_tsb_ei_points'] = round(max(rp[('base', p)] for p in ['PM', 'IM', 'TSB', 'TSBT', 'EI']) - min(rp[('base', p)] for p in ['PM', 'IM', 'TSB', 'TSBT', 'EI']), 1)
S.update({f'diag_{k}_{kk}': (round(vv, 3) if isinstance(vv, float) else vv)
          for k, v in json.load(open(R + 'regime_diagnostic.json')).items() for kk, vv in v.items()})
S.update({f'frn_{k}': (round(v, 3) if isinstance(v, float) else v) for k, v in json.load(open(R + 'frnlt_censoring.json')).items()})
S['diag_daily_share_Lambda_plus_le6_pct'] = round(100 * (1 - S['diag_daily_share_Lambda_plus_gt6']), 1)
S['diag_weekly_median_Lambda_plus_rounded'] = int(round(S['diag_weekly_median_Lambda_plus']))
vc = json.load(open(R + 'daily_validation_check.json'))
S['val2013_n'] = vc['n']; S['val2013_PM'] = round(vc['share']['PM'], 1); S['val2013_TSB'] = round(vc['share']['TSB'], 1)
meta = json.load(open(R + 'm5_episodes_meta.json'))
S['m5_items'] = len(meta['items']); S['m5_episodes'] = len(meta['episodes'])
S['m5_test_episodes'] = sum(1 for e in meta['episodes'] if e['year'] >= 2014)
# ---------------- additional diagnostics ----------------
from scipy.stats import spearmanr  # noqa: E402
S['e1_spearman_gap_pm_vs_Lambda_plus'] = round(float(spearmanr(d.g_pm, d.stocked_rate)[0]), 2)
S['e1_spearman_gap_pm_vs_N'] = round(float(spearmanr(d.g_pm, d.N)[0]), 2)
if S.get('e5_bin_0_3_p') is not None:
    S['e5_bin_0_3_p_holm4'] = round(min(1.0, 4 * S['e5_bin_0_3_p']), 2)
for f, pre in [('e2r_semi', 'e2r_grad'), ('e2r_semi_sharp', 'e2r_sharp')]:
    dd = pd.read_csv(R + f + '.csv')
    S[f'{pre}_itemseasons'] = int(dd.groupby(['item', 'year']).ngroups)
    for N, gN in dd.groupby('N'):
        tot = gN.groupby('policy').profit.sum()
        for pol in ('PM', 'IM', 'EI', 'TSB', 'CAL'):
            S[f'{pre}_N{int(N)}_{pol}'] = round(100 * tot[pol] / tot['ORACLE'], 1)
        x = gN.groupby(['item', 'year', 'policy']).profit.mean().unstack()
        for alt in ('EI', 'IM'):
            dif = x.PM - x[alt]
            S[f'{pre}_N{int(N)}_pm_vs_{alt}_p'] = float(f"{wilcoxon(dif).pvalue:.1e}") if (dif != 0).any() else None
        sums = gN.groupby('policy')[['salvaged', 'ordered', 'lost', 'demand']].sum()
        for pol in ('PM', 'EI'):
            S[f'{pre}_N{int(N)}_{pol}_waste_pct'] = round(100 * sums.loc[pol, 'salvaged'] / sums.loc[pol, 'ordered'], 1)
            S[f'{pre}_N{int(N)}_{pol}_lost_pct'] = round(100 * sums.loc[pol, 'lost'] / sums.loc[pol, 'demand'], 1)
# ---------------- E10 TSB with a stocking floor (calibrated daily perishable) ----------------
for v in ['perish', 'perish_end', 'perish_disp']:
    a_ = pd.read_csv(R + f'e8_daily_{v}.csv')
    keys = ['item', 'year', 'N', 'rep']
    parts = [a_]
    for fn in [f'e10_daily_{v}_tsbfloor.csv', f'e10c_daily_{v}_tsbfo.csv', f'e10d_daily_{v}_tsbm.csv'] + ([f'e10b_daily_{v}_tsbfc.csv'] if v == 'perish' else []):
        b_ = pd.read_csv(R + fn)
        chk = a_[a_.policy == 'ORACLE'].merge(b_[b_.policy == 'ORACLE'], on=keys, suffixes=('', '_b'))
        S[f'e10_{v}_oracle_match_{fn[:-4]}'] = bool(np.allclose(chk.profit, chk.profit_b))
        have = set(pd.concat(parts).policy)
        parts.append(b_[b_.policy.isin(['TSBF', 'TSBFT', 'TSBFC', 'TSBFO', 'TSBM']) & ~b_.policy.isin(have)])
    e_ = pd.concat(parts, ignore_index=True)
    for N, g in e_.groupby('N'):
        PV = g.pivot_table(index=keys[:2] + ['rep'], columns='policy', values='profit')
        rel = 100 * PV.sum() / PV['ORACLE'].sum()
        Q = PV.groupby(level=[0, 1]).mean()
        for pol in [c_ for c_ in ['TSBF', 'TSBFT', 'TSBFC', 'TSBFO', 'TSBM'] if c_ in PV.columns]:
            S[f'e10_{v}_N{N}_{pol}'] = round(rel[pol], 1)
            x = Q.PM - Q[pol]
            S[f'e10_{v}_N{N}_pm_vs_{pol}_p'] = float(f"{wilcoxon(x).pvalue:.1e}")
            S[f'e10_{v}_N{N}_pm_minus_{pol}_pts'] = round(rel['PM'] - rel[pol], 1)
        g2 = g.groupby('policy')[['salvaged', 'ordered', 'lost', 'demand']].sum()
        for pol in [c_ for c_ in ['TSBT', 'TSBFT', 'TSBFC', 'TSBFO', 'TSBM'] if c_ in g2.index]:
            S[f'e10_{v}_N{N}_waste_{pol}'] = round(100 * g2.loc[pol, 'salvaged'] / g2.loc[pol, 'ordered'], 1)
            S[f'e10_{v}_N{N}_lost_{pol}'] = round(100 * g2.loc[pol, 'lost'] / g2.loc[pol, 'demand'], 1)
        S[f'e10_{v}_N{N}_lost_PM'] = round(100 * g2.loc['PM', 'lost'] / g2.loc['PM', 'demand'], 1)
        S[f'e10_{v}_N{N}_waste_PM_'] = round(100 * g2.loc['PM', 'salvaged'] / g2.loc['PM', 'ordered'], 1)

# ---------------- E11 weather-ended seasons in FreshRetailNet-LT ----------------
fm = json.load(open(R + 'frn_weather_meta.json'))
em = pd.DataFrame(fm['episodes'])
S['e11_networks'] = int(len(em)); S['e11_T_end'] = round(fm['T_END'], 1)
S['e11_products'] = int(em['product'].nunique()); S['e11_cities'] = int(em.city.nunique())
S['e11_net_2023'] = int((em.year == 2023).sum()); S['e11_net_2024'] = int((em.year == 2024).sum())
S['e11_median_corr_temp'] = round(float(em.corr_temp.median()), 2)
S['e11_median_dec_over_aug_pct'] = round(100 * float(em.dec_over_aug.median()), 1)
S['e11_median_change_minus_weather_days'] = round(float((em.demand_change_day - em.weather_end_day).median()), 1)
rho = spearmanr(em.weather_end_day, em.demand_change_day)
S['e11_rho_weather_change'] = round(float(rho.correlation), 2); S['e11_rho_weather_change_p'] = float(f"{rho.pvalue:.1e}")
S['e11_weather_end_iqr'] = [int(em.weather_end_day.quantile(0.25)), int(em.weather_end_day.quantile(0.75))]
S['e11_median_stores'] = float(pd.Series([len(x) for x in em.stores]).median())
w11 = pd.read_csv(R + 'e11_frn_weather_replay.csv')
w11b = pd.read_csv(R + 'e11b_frn_weather_tsbm.csv')
chk11 = w11[w11.policy == 'PM'].merge(w11b[w11b.policy == 'PM'], on=['index', 'rate'])
S['e11_tsbm_pm_match'] = bool(np.allclose(chk11.profit_x, chk11.profit_y))
w11 = pd.concat([w11, w11b[w11b.policy == 'TSBM']], ignore_index=True); w11 = w11[w11.perfect_info > 0]
rows11 = []
for rate, g in w11.groupby('rate'):
    PV = g.pivot_table(index='index', columns='policy', values='profit')
    PI = g[g.policy == 'PM'].set_index('index').perfect_info
    rel = 100 * PV.sum() / PI.sum()
    U = g.pivot_table(index='index', columns='policy', values='unstocked_before_weather_end')
    tag = str(rate).replace('.', 'p')
    rr = dict(rate=rate)
    for pol in ['PM', 'IM', 'EI', 'TSBT', 'TSBM', 'TSBFT', 'TSBFC', 'CALT']:
        S[f'e11_r{tag}_{pol}'] = round(rel[pol], 1); rr[pol] = rel[pol]
        S[f'e11_r{tag}_{pol}_unstocked_pct'] = round(100 * float(U[pol].mean()), 1); rr[pol + '_u'] = 100 * float(U[pol].mean())
    for b_ in ['IM', 'EI', 'TSBT', 'TSBM', 'TSBFT', 'TSBFC', 'CALT']:
        x = PV.PM - PV[b_]
        S[f'e11_r{tag}_pm_vs_{b_}_p'] = float(f"{wilcoxon(x).pvalue:.1e}") if (x != 0).any() else None
        S[f'e11_r{tag}_pm_minus_{b_}_median_pts'] = round(float((100 * x / PI).median()), 2)
    du = (U.IM - U.PM).dropna()
    S[f'e11_r{tag}_unstocked_im_minus_pm_p'] = float(f"{wilcoxon(du).pvalue:.1e}") if (du != 0).any() else None
    L = g[g.policy == 'PM'].set_index('index').Lambda_plus
    S[f'e11_r{tag}_median_Lambda_plus'] = round(float(L.median()), 1)
    diff = 100 * (PV.PM - PV.IM) / PI
    rr_ = spearmanr(L.loc[diff.index], diff)
    S[f'e11_r{tag}_rho_gain_Lambda'] = round(float(rr_.correlation), 2); S[f'e11_r{tag}_rho_gain_Lambda_p'] = float(f"{rr_.pvalue:.1e}")
    S[f'e11_r{tag}_n'] = int(len(PV))
    rows11.append(rr)
PCT = chr(92) + '%'
with open('tables/e11_frn_weather.tex', 'w') as f:
    f.write('\\begin{table}[t!]\n\\centering\\small\n\\caption{Retrospective replay of weather-ended seasons in FreshRetailNet-LT (60 outcome-screened city networks, priors from the other 59, perishable stock, daily review, reconstructed demand): realized profit as a percentage of the perfect-information profit and, in parentheses, the share of store-days before the weather marker on which the store held no stock (' + PCT + '). Pack size is set so that the median store sells the stated number of packs per day in July. TSB$^*$ is tuned and censoring-aware; TSB-M$^*$ additionally tunes a multiplier on its forecast.}\\label{tab:e11}\n')
    f.write('\\begin{tabularx}{\\textwidth}{@{}lRRRRRR@{}}\n\\toprule\nPacks/day & PM & IM & End-ignorant & TSB$^*$ & TSB-M$^*$ & Calendar$^*$\\\\\n\\midrule\n')
    for rr in rows11:
        cells = ' & '.join(f"{rr[p_]:.1f} ({rr[p_ + '_u']:.1f})" for p_ in ['PM', 'IM', 'EI', 'TSBT', 'TSBM', 'CALT'])
        f.write(f"{rr['rate']:g} & {cells}\\\\\n")
    f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n')

# ======================= =======================
R1 = R + 'r1/'
if os.path.exists(R1 + 'e1_exact_summary.json'):
    ex = json.load(open(R1 + 'e1_exact_summary.json')); xx = json.load(open(R1 + 'e1_exact_extra.json'))
    for k_, v_ in ex.items():
        if isinstance(v_, (int, float)) and not isinstance(v_, bool):
            S[f'r1_e1_{k_}'] = v_
    for r_ in ex['byN']:
        for k_, v_ in r_.items():
            if k_ != 'N':
                S[f"r1_e1_N{r_['N']}_{k_}"] = v_
    for b_ in ex['bins']:
        S[f"r1_e1_bin_{b_['lo']}_{int(b_['hi']) if b_['hi'] < 1e8 else 'inf'}_pm_gap"] = b_['pm_gap']
    S.update({f'r1_e1x_{k_}': v_ for k_, v_ in xx.items() if isinstance(v_, (int, float))})
    we = json.load(open(R1 + 'worked_example.json'))
    for c_, d_ in we.items():
        for k_ in ('Lambda_plus', 'nstar', 'bstar', 'U2', 'cutoff', 'V_PM', 'V_IM', 'V_ISO', 'V_OPT_UB', 'P_stop'):
            S[f'r1_we_{c_}_{k_}'] = d_[k_]
        S[f'r1_we_{c_}_kappa'] = d_['kappa'][0]; S[f'r1_we_{c_}_path'] = d_['path']
        S[f'r1_we_{c_}_pm_gap_pct'] = 100 * (d_['V_OPT_UB'] - d_['V_PM']) / d_['V_OPT_UB']
        S[f'r1_we_{c_}_im_over_pm_pct'] = 100 * (d_['V_IM'] - d_['V_PM']) / d_['V_IM']
    pa = json.load(open(R1 + 'purge_audit.json'))
    S['r1_purge_pairs'] = pa['overlapping_pairs']; S['r1_purge_max_one'] = pa['max_overlap_one_test']; S['r1_purge_changed'] = pa['n_changed']
    for y_, d_ in pa['by_year'].items():
        S[f'r1_purge_{y_}_tests'] = d_['tests']; S[f'r1_purge_{y_}_overlap'] = d_['with_overlap']
    mt = json.load(open(R + 'm5_episodes_meta.json'))
    aff_ = set(open(R1 + 'affected_tests.txt').read().split())
    cal_ = [e for e in mt['episodes'] if e['year'] >= 2014][::3]
    S['r1_purge_calibrated_affected'] = sum(f"{e['item']}:{e['year']}" in aff_ for e in cal_); S['r1_purge_calibrated_n'] = len(cal_)
if os.path.exists(R1 + 'e1_exact_factors.json'):   # exact factor effects
    for f_, d_ in json.load(open(R1 + 'e1_exact_factors.json')).items():
        for lev_, v_ in d_.items():
            for p_, x_ in v_.items():
                S[f'r1_e1f_{f_}_{lev_}_{p_}'] = x_
# calibrated table with the strongest tuned forecast beside PM and IM, and item-season intervals
TAB6b = ['PM', 'PMP', 'IM', 'EI', 'TSBT', 'TSBM', 'CALT']
def _blk(v):
    a_ = pd.read_csv(R + f'e8_daily_{v}.csv'); b_ = pd.read_csv(R + f'e10d_daily_{v}_tsbm.csv')
    return pd.concat([a_, b_[b_.policy == 'TSBM']], ignore_index=True)
with open('tables/e6_daily_perishable.tex', 'w') as f:
    f.write('\\begin{table}[t!]\n\\centering\\small\n\\caption{Calibrated perishable networks managed daily (182-day season, unknown rates): profit summed over item-seasons and replicates as a percentage of the summed profit of the clairvoyant policy that knows the season end, decline and rates and stocks myopically. PMP adds the generic one-unit probe of the general model. TSB$^*$ (censoring-aware) and Calendar$^*$ are tuned on two training draws; TSB-M$^*$ also tunes a multiplier on its forecast. The lower blocks draw the data with the change day 21 days later than the prior implies or with more dispersed store rates, while every policy keeps the fitted prior.}\\label{tab:e6}\n')
    f.write('\\begin{tabularx}{\\textwidth}{@{}llRRRRRRR@{}}\n\\toprule\nData & $N$ & PM & PMP & IM & End-ign. & TSB$^*$ & TSB-M$^*$ & Cal.$^*$\\\\\n\\midrule\n')
    rngi = np.random.default_rng(23)
    for j, (v, lab) in enumerate(BLOCKS):
        e_ = _blk(v)
        for N in [1, 2, 5, 10]:
            g = e_[e_.N == N]
            PV = g.pivot_table(index=['item', 'year', 'rep'], columns='policy', values='profit')
            rel = 100 * PV.sum() / PV['ORACLE'].sum()
            f.write(f"{lab if N == 1 else ''} & {N} & " + ' & '.join(f"{rel[p_]:.1f}" for p_ in TAB6b) + '\\\\\n')
            Q = PV.groupby(level=[0, 1]).mean(); Q = Q[Q.ORACLE > 0]
            for b_ in ['IM', 'TSBM', 'EI']:
                # summed-profit difference as % of summed clairvoyant profit (the table's estimand), resampled by item
                d_ = pd.DataFrame({'diff': Q.PM - Q[b_], 'orc': Q.ORACLE}).reset_index()
                gs = d_.groupby('item')[['diff', 'orc']].sum(); it_ = gs.index.values
                full_ = 100 * gs['diff'].sum() / gs['orc'].sum()
                bs_ = [100 * gs['diff'].loc[pk].sum() / gs['orc'].loc[pk].sum() for pk in (rngi.choice(it_, len(it_)) for _ in range(2000))]
                S[f'r1_e6_{v}_N{N}_pm_minus_{b_}_sum_ci'] = [round(float(full_), 2), round(float(np.quantile(bs_, 0.025)), 2), round(float(np.quantile(bs_, 0.975)), 2)]
                dpt = 100 * (Q.PM - Q[b_]) / Q.ORACLE
                S[f'r1_e6_{v}_N{N}_pm_minus_{b_}_median_pts'] = round(float(dpt.median()), 2)
                S[f'r1_e6_{v}_N{N}_{b_}'] = round(float(rel[b_]), 1)
        if j < len(BLOCKS) - 1:
            f.write('\\addlinespace\n')
    f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n')
# FreshRetailNet: city-clustered intervals (retrospective design) and the forward holdout
def _city_ci(df, pols, B=2000, seed=29):
    rng_ = np.random.default_rng(seed); out_ = {}
    cities = df.city.unique()
    for rate, g in df.groupby('rate'):
        PV = g.pivot_table(index=['index', 'city'], columns='policy', values='profit')
        PI = g[g.policy == 'PM'].set_index(['index', 'city']).perfect_info
        U = g.pivot_table(index=['index', 'city'], columns='policy', values='unstocked_before_weather_end', dropna=False).reindex(PV.index)
        tag = str(rate).replace('.', 'p')
        for b_ in pols:
            def stat(idx):
                pv, pi_, u = PV.loc[idx], PI.loc[idx], U.loc[idx]
                du = (u.PM - u[b_]).dropna()
                return 100 * (pv.PM.sum() - pv[b_].sum()) / pi_.sum(), 100 * du.mean()
            full = stat(PV.index)
            bs_ = []
            for _ in range(B):
                pick = rng_.choice(cities, len(cities))
                idx = [i for c_ in pick for i in PV.index[PV.index.get_level_values(1) == c_]]
                bs_.append(stat(idx))
            bs_ = np.array(bs_)
            out_[(tag, b_)] = dict(profit=[round(full[0], 2), round(float(np.quantile(bs_[:, 0], .025)), 2), round(float(np.quantile(bs_[:, 0], .975)), 2)],
                                   unstocked=[round(full[1], 2), round(float(np.nanquantile(bs_[:, 1], .025)), 2), round(float(np.nanquantile(bs_[:, 1], .975)), 2)])
    return out_
for (tag, b_), d_ in _city_ci(w11, ['IM', 'EI', 'TSBM', 'CALT']).items():
    S[f'r1_e11_r{tag}_pm_minus_{b_}_profit_ci'] = d_['profit']; S[f'r1_e11_r{tag}_pm_minus_{b_}_unstocked_ci'] = d_['unstocked']
for rate, g in w11.groupby('rate'):
    tag = str(rate).replace('.', 'p'); U = g.pivot_table(index='index', columns='policy', values='unstocked_before_weather_end')
    S[f'r1_e11_r{tag}_unstocked_n'] = int(U.PM.notna().sum())
if os.path.exists(R1 + 'e12_frn_forward.csv'):
    w12 = pd.read_csv(R1 + 'e12_frn_forward.csv'); w12 = w12[w12.perfect_info > 0]
    fm12 = json.load(open(R1 + 'frn_weather_r1_meta.json')); em12 = pd.DataFrame(fm12['episodes'])
    S['r1_e12_T_end_city'] = round(fm12['T_END_CITY'], 1)
    p23_ = {e['product'] for e in fm12['episodes'] if e['year'] == 2023}
    S['r1_e12_preseason_eligible'] = sum(e['product'] in p23_ for e in fm12['episodes'] if e['year'] == 2024)
    S['r1_e12_ten_store_networks'] = sum(len(e['stores']) == 10 for e in fm12['episodes'])
    S['r1_e12_city_years'] = len({(e['city'], e['year']) for e in fm12['episodes']})
    t24 = em12[em12.year == 2024]
    rho12 = spearmanr(t24.weather_end_day_city, t24.demand_change_day)
    S['r1_e12_rho_marker_change'] = round(float(rho12.correlation), 2); S['r1_e12_rho_p'] = float(f"{rho12.pvalue:.1e}")
    S['r1_e12_networks'] = int(w12['index'].nunique()); S['r1_e12_cities'] = int(w12.city.nunique()); S['r1_e12_products'] = int(w12['product'].nunique())
    rows12 = []
    for rate, g in w12.groupby('rate'):
        tag = str(rate).replace('.', 'p')
        PV = g.pivot_table(index='index', columns='policy', values='profit'); PI = g[g.policy == 'PM'].set_index('index').perfect_info
        rel = 100 * PV.sum() / PI.sum()
        rr = dict(rate=rate)
        for pol in ['PM', 'IM', 'EI', 'TSBT', 'TSBM', 'CALT', 'WX']:
            gp = g[g.policy == pol]
            pre = gp.pre_days.sum()
            S[f'r1_e12_r{tag}_{pol}'] = round(float(rel[pol]), 1); rr[pol] = rel[pol]
            S[f'r1_e12_r{tag}_{pol}_unstocked_pct'] = round(100 * float(gp.unstocked_before_weather_end.mean()), 1); rr[pol + '_u'] = 100 * float(gp.unstocked_before_weather_end.mean())
            S[f'r1_e12_r{tag}_{pol}_zero_init_pct'] = round(100 * gp.pre_zero_init.sum() / max(pre, 1), 1)
            S[f'r1_e12_r{tag}_{pol}_zero_temp_pct'] = round(100 * gp.pre_zero_temp.sum() / max(pre, 1), 1)
            S[f'r1_e12_r{tag}_{pol}_zero_term_pct'] = round(100 * gp.pre_zero_term.sum() / max(pre, 1), 1)
            S[f'r1_e12_r{tag}_{pol}_net_stop_before_marker'] = int(gp.network_stop_before_marker.sum())
            S[f'r1_e12_r{tag}_{pol}_unstocked_sustained_pct'] = round(100 * float(gp.unstocked_before_sustained.mean()), 1)
            rr[pol + '_term'] = 100 * gp.pre_zero_term.sum() / max(pre, 1); rr[pol + '_temp'] = 100 * gp.pre_zero_temp.sum() / max(pre, 1)
        S[f'r1_e12_r{tag}_n'] = int(len(PV)); S[f'r1_e12_r{tag}_unstocked_n'] = int(g[g.policy == 'PM'].pre_days.gt(0).sum())
        for b_ in ['IM', 'EI', 'TSBT', 'TSBM', 'CALT', 'WX']:
            x = PV.PM - PV[b_]
            S[f'r1_e12_r{tag}_pm_vs_{b_}_p'] = float(f"{wilcoxon(x).pvalue:.1e}") if (x != 0).any() else None
        rows12.append(rr)
    for (tag, b_), d_ in _city_ci(w12, ['IM', 'EI', 'TSBT', 'TSBM', 'CALT', 'WX']).items():
        S[f'r1_e12_r{tag}_pm_minus_{b_}_profit_ci'] = d_['profit']; S[f'r1_e12_r{tag}_pm_minus_{b_}_unstocked_ci'] = d_['unstocked']
    with open('tables/e12_frn_forward.tex', 'w') as f:
        f.write('\\begin{table}[t!]\n\\centering\\small\n\\caption{Forward holdout on FreshRetailNet-LT: ' + str(S['r1_e12_networks']) + ' temperature-marked city networks of 2024, with the temperature threshold and the change and decline priors taken from the 15 networks of 2023; tuned rules are tuned per network on two trajectories simulated from those priors (perishable stock, daily review, reconstructed demand). Realized profit summed over networks as a percentage of the summed perfect-information profit and, in parentheses, the share of store-days before the city temperature marker on which a store held no stock (equal-weighted mean over networks, ' + PCT + '; 0.0 can be a positive share below 0.05). WX stocks like the calendar rule until the day after the marker is first observed.}\\label{tab:e12}\n')
        f.write('\\begin{tabularx}{\\textwidth}{@{}lRRRRRRR@{}}\n\\toprule\nPacks/day & PM & IM & End-ign. & TSB$^*$ & TSB-M$^*$ & Cal.$^*$ & WX\\\\\n\\midrule\n')
        for rr in rows12:
            f.write(f"{rr['rate']:g} & " + ' & '.join(f"{rr[p_]:.1f} ({rr[p_ + '_u']:.1f})" for p_ in ['PM', 'IM', 'EI', 'TSBT', 'TSBM', 'CALT', 'WX']) + '\\\\\n')
        f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n')

se = json.load(open(R + 'state_end_check.json'))
S.update({f'state_{k}': v for k, v in se.items()})
json.dump(S, open(out_json, 'w'), indent=1)
print(json.dumps(S, indent=0)[:3000])
