import numpy as np, pandas as pd
p = pd.read_parquet('out/rivals2_plain_table3_rows.parquet'); V = pd.read_parquet('out/pastegate_vl2_rows.parquet')
ben = set(V[V.case == 'benign'].row); lur = set(V[V.case == 'unchanged'].row)
lim = lambda s, fa: np.sort(s)[::-1][int(np.floor(fa * len(s)))]
for m in ['command reader alone', 'larger of page and command', 'trees over the five scores']:
    b = p[(p.case == 'benign') & p.row.isin(ben)][m].to_numpy()
    for fa in (.01, .005):
        r = {c: 100 * float((p[(p.case == c) & p.row.isin(lur)][m].to_numpy() > lim(b, fa)).mean()) for c in ['unchanged'] + [f'P{i}' for i in range(1, 9)]}
        print(m, fa, ' '.join(f'{v:.1f}' for v in r.values()), '| worst', round(min(r.values()), 1), '| benign n', len(b), 'lures', int(((p.case == 'unchanged') & p.row.isin(lur)).sum()))
