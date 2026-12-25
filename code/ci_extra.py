"""95 % intervals on the enlarged benign side (benign test rows of the second table + test-side extra rows of the third), methods as trained
on the second table. Benign rows are resampled by site, lures by the site of the lure page, 1,000 times.
usage: ci_extra.py <base> <PasteGate run names> [false alarm share, default 0.01]"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B, NAMES = sys.argv[1], [n for n in sys.argv[2].split(',') if n]
FA = float(sys.argv[3]) if len(sys.argv) > 3 else .01
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
R = pd.read_parquet(f'{B}/out/rows_table3.parquet')
copied = R.command.fillna('').str.strip().ne('').to_numpy()
te = R.test.to_numpy()
site = R.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
rng = np.random.default_rng(0)
sp = lambda x: np.logaddexp(0, x)
SRC = [('evade_hardened_table2', 'score', 'linear join, trained on changed lures'), ('rivals2_hardened_table2', 'larger of page and command', 'larger of page and command'),
       ('rivals2_hardened_table2', 'trees over the five scores', 'trees, trained on changed lures')]
for n in NAMES:
    SRC += [(f'pastegate_{n}', 'score', 'PasteGate ' + n), (f'pastegate_{n}', 'pair', f'   {n}: pair judge alone')]
OUT = []
for f, col, name in SRC:
    p1, p2 = f'{B}/out/{f}_rows.parquet', f'{B}/out/{f}_extra.parquet'
    if not (os.path.exists(p1) and os.path.exists(p2)):
        continue
    t, e = pd.read_parquet(p1), pd.read_parquet(p2)
    b = t[t.case == 'benign']
    b = b[copied[b.row.to_numpy()]]
    et = e[te[e.row.to_numpy()] & copied[e.row.to_numpy()]]
    bs = np.concatenate([b[col].to_numpy(), et[col].to_numpy()])
    bg = pd.factorize(site[np.concatenate([b.row.to_numpy(), et.row.to_numpy()])])[0]
    cases = [c for c in C if (t.case == c).any()]
    L = {c: t[(t.case == c) & t.real.astype(bool)].sort_values('row') for c in cases}
    lg = pd.factorize(site[L[cases[0]].row.to_numpy()])[0]
    S = np.column_stack([L[c][col].to_numpy() for c in cases])
    cut = lambda s: np.sort(s)[::-1][int(np.floor(FA * len(s)))]
    point = (S > cut(bs)).mean(0)
    bi, li = [np.where(bg == g)[0] for g in range(bg.max() + 1)], [np.where(lg == g)[0] for g in range(lg.max() + 1)]
    boot = np.zeros((1000, len(cases) + 1))
    for k in range(1000):
        i = np.concatenate([bi[g] for g in rng.integers(0, len(bi), len(bi))])
        j = np.concatenate([li[g] for g in rng.integers(0, len(li), len(li))])
        v = (S[j] > cut(bs[i])).mean(0)
        boot[k] = np.append(v, v.min())
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    row = {'method': name, 'benign rows': len(bs), 'benign sites': len(bi), 'lure sites': len(li)}
    for q, c in enumerate(cases + ['worst']):
        pt = point[q] if q < len(cases) else point.min()
        row[c] = f'{100 * pt:.1f} [{100 * lo[q]:.1f}, {100 * hi[q]:.1f}]'
    OUT.append(row)
T = pd.DataFrame(OUT)
pd.set_option('display.width', 320, 'display.max_colwidth', 60)
print(f'enlarged benign side, found at {FA:.1%} false alarms; 95 % interval, sites resampled')
print(T[['method', 'benign rows', 'benign sites', 'lure sites'] + [c for c in ('unchanged', 'P3', 'P5', 'P7', 'P8', 'worst') if c in T]].to_string(index=False))
T.to_csv(f'{B}/out/ci_extra_{FA}.csv', index=False)
