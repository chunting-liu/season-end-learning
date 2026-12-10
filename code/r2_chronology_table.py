"""Table of the M5 chronology sensitivity and a consistency check.
Usage: r2_chronology_table.py chronology_sensitivity.json out.tex"""
import json, sys
d = json.load(open(sys.argv[1]))
names = dict(base='Weekly base', lowmargin='Low margin', highmargin='High margin', nosalvage='No salvage',
             lead1='Lead time', lead1aware='Lead-aware', daily='Daily', dailyperish='Daily perish.')
flips = []
for s in names:
    for b in ['IM', 'EI', 'TSBT', 'CALT']:
        ex = lambda r: None if r is None else (r[1] > 0 or r[2] < 0)
        base = ex(d['all'][s].get(f'pm_minus_{b}'))
        for v in ['S1', 'S2']:
            r = d[v][s].get(f'pm_minus_{b}')
            if r is not None and (ex(r) != base or (r[0] > 0) != (d['all'][s][f'pm_minus_{b}'][0] > 0)):
                flips.append((s, b, v, d['all'][s][f'pm_minus_{b}'], r))
print('flips', flips)
f = open(sys.argv[2], 'w')
f.write('\\begin{table}[h]\n\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\caption{M5 replay without the test seasons affected by the item screen: PM minus IM and PM minus tuned TSB, '
        r'difference of summed profits in points of the summed perfect-information profit, with 95\% intervals resampling items. '
        f"All: {d['all']['base']['seasons']} scored seasons; S1: {d['S1']['base']['seasons']} (12 affected seasons dropped, one of them unscored); "
        f"S2: {d['S2']['base']['seasons']} seasons of {d['S2']['base']['items']} items (also every season of the 11 late-screened items).}}\\label{{tab:chron}}\n")
f.write('\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}Xrrrrrr@{}}\n\\toprule\n& \\multicolumn{3}{c}{PM$-$IM} & \\multicolumn{3}{c}{PM$-$TSB$^*$}\\\\\n'
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nSetting & All & S1 & S2 & All & S1 & S2\\\\\n\\midrule\n')
z = lambda x: f"{x:.1f}".replace('-0.0', '0.0')
c = lambda r: f"{z(r[0])} [{z(r[1])},{z(r[2])}]".replace('-', '$-$')
for s, nm in names.items():
    f.write(nm + ' & ' + ' & '.join(c(d[v][s]['pm_minus_IM']) for v in ['all', 'S1', 'S2']) + ' & ' +
            ' & '.join(c(d[v][s]['pm_minus_TSBT']) for v in ['all', 'S1', 'S2']) + '\\\\\n')
f.write('\\bottomrule\n\\end{tabularx}\n\\end{table}\n'); f.close()
