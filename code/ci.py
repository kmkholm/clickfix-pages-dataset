"""95 % intervals for the fair-protocol numbers: benign rows are resampled by site and lures by the site of the lure page (1,000 times),
so that many rows of one site do not count as independent. usage: ci.py <base> <table> <PasteGate run names> [false alarm share, default 0.01]"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B, TABLE, NAMES = sys.argv[1], sys.argv[2], [n for n in sys.argv[3].split(',') if n]
FA = float(sys.argv[4]) if len(sys.argv) > 4 else .01
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
R = pd.read_parquet(f'{B}/out/rows_{TABLE}.parquet')
copied = R.command.fillna('').str.strip().ne('').to_numpy()
site = R.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
rng = np.random.default_rng(0)
SRC = [(f'evade_hardened_{TABLE}_rows', 'score', 'linear join of five readers, trained on changed lures'), (f'rivals2_hardened_{TABLE}_rows', 'trees over the five scores', 'trees over the five scores, trained on changed lures'),
       (f'rivals2_plain_{TABLE}_rows', 'command reader alone', 'command reader alone (site hidden)')] + [(f'pastegate_{n}_rows', 'score', 'PasteGate ' + n) for n in NAMES]
OUT = []
for f, col, name in SRC:
    p = f'{B}/out/{f}.parquet'
    if not os.path.exists(p):
        continue
    t = pd.read_parquet(p)
    b = t[t.case == 'benign']
    b = b[copied[b.row.to_numpy()]]
    bs, bg = b[col].to_numpy(), pd.factorize(site[b.row.to_numpy()])[0]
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
    row = {'method': name, 'benign sites': len(bi), 'lure sites': len(li)}
    for q, c in enumerate(cases + ['worst']):
        pt = point[q] if q < len(cases) else point.min()
        row[c] = f'{100 * pt:.1f} [{100 * lo[q]:.1f}, {100 * hi[q]:.1f}]'
    OUT.append(row)
T = pd.DataFrame(OUT)
pd.set_option('display.width', 320, 'display.max_colwidth', 60)
print(f'found at {FA:.1%} false alarms on benign test rows that copied a text, later lures with a real command; 95 % interval, sites resampled')
print(T[['method', 'benign sites', 'lure sites'] + [c for c in ('unchanged', 'P3', 'P5', 'P7', 'P8', 'worst') if c in T]].to_string(index=False))
T.to_csv(f'{B}/out/ci_{TABLE}_{FA}.csv', index=False)
