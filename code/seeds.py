"""Spread over training draws (seeds) under the fair protocol: false alarms on the benign test rows that copied a text,
found = share of later lures with a real command above the limit. Prints every seed and the mean with the lowest and highest value.
usage: seeds.py <base> <table> <PasteGate run names of the same design, comma separated>"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B, TABLE, NAMES = sys.argv[1], sys.argv[2], [n for n in sys.argv[3].split(',') if n]
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
R = pd.read_parquet(f'{B}/out/rows_{TABLE}.parquet')
copied = R.command.fillna('').str.strip().ne('').to_numpy()
G = [('linear join of five readers, trained on changed lures', [(f'evade_hardened_{TABLE}{s}_rows', 'score') for s in ('', '_s1', '_s2')]),
     ('larger of page and command, trained on changed lures', [(f'rivals2_hardened_{TABLE}{s}_rows', 'larger of page and command') for s in ('', '_s1', '_s2')]),
     ('trees over the five scores, trained on changed lures', [(f'rivals2_hardened_{TABLE}{s}_rows', 'trees over the five scores') for s in ('', '_s1', '_s2')]),
     ('PasteGate ' + '/'.join(NAMES), [(f'pastegate_{n}_rows', 'score') for n in NAMES])]
OUT = []
for name, files in G:
    for fa in (.01, .005):
        V = []
        for f, col in files:
            p = f'{B}/out/{f}.parquet'
            if not os.path.exists(p):
                continue
            t = pd.read_parquet(p)
            b = t[t.case == 'benign']
            s = b[col].to_numpy()[copied[b.row.to_numpy()]]
            th = np.sort(s)[::-1][int(np.floor(fa * len(s)))]
            v = [float((t[(t.case == c) & t.real.astype(bool)][col].to_numpy() > th).mean()) if (t.case == c).any() else np.nan for c in C]
            V.append(v + [np.nanmin(v)])
        if not V:
            continue
        V = 100 * np.array(V)
        row = {'method': name, 'false alarms': f'{fa:.1%}', 'seeds': len(V)}
        for q, c in enumerate(C + ['worst']):
            row[c] = f'{np.nanmean(V[:, q]):.1f} ({np.nanmin(V[:, q]):.1f}-{np.nanmax(V[:, q]):.1f})' if len(V) > 1 else f'{V[0, q]:.1f}'
        OUT.append(row)
        for k, v in enumerate(V):
            OUT.append(dict({'method': f'    draw {k}', 'false alarms': f'{fa:.1%}', 'seeds': 1}, **{c: f'{x:.1f}' for c, x in zip(C + ['worst'], v)}))
T = pd.DataFrame(OUT)
pd.set_option('display.width', 330, 'display.max_colwidth', 60, 'display.max_rows', 200)
print('found (%), mean over training draws with the lowest and highest value')
print(T[['method', 'false alarms', 'seeds', 'unchanged', 'P3', 'P4', 'P5', 'P7', 'P8', 'worst']].to_string(index=False))
T.to_csv(f'{B}/out/seeds_{TABLE}.csv', index=False)
