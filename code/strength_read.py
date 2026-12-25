"""Tables of the four further checks from the stored scores (no model run). usage: strength_read.py <base> <name>"""
import os, sys
import numpy as np, pandas as pd
B, NAME = sys.argv[1], sys.argv[2]
sys.stdout.reconfigure(encoding='utf8')
O = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
S = pd.read_parquet(f'{B}/out/pastegate_{NAME}_strength.parquet')
R = pd.read_parquet(f'{B}/out/rows_table3.parquet')
site = R.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
lim = lambda s, fa: np.sort(np.asarray(s))[::-1][int(np.floor(fa * len(s)))]
pct = lambda x: round(100 * float(np.mean(x)), 1)
ben = O[O.case == 'benign']
CASES = ['unchanged'] + [f'P{k}' for k in range(1, 9)]
print('== stored rows scored again'); st = S[S.check == 'stored']
for p, g in st.groupby('case'):
    s0 = O[O.case == p].set_index('row').reindex(g.row).score.to_numpy(); t = lim(ben.score, .01)
    print(p, len(g), 'largest difference', round(float(np.abs(g.score.to_numpy() - s0).max()), 3), 'same decision at 1 %', pct((g.score.to_numpy() > t) == (s0 > t)))
A = S[S.check == 'limit']
print('== limit fixed on the set-aside training events:', len(A), 'events,', len(set(site[A.row])), 'sites')
for fa in (.01, .005):
    t, t2 = lim(A.score, fa), lim(ben.score, fa); fp = ben.score.to_numpy() > t
    g = np.random.default_rng(0); u = np.unique(site[ben.row]); ix = {s: np.where(site[ben.row] == s)[0] for s in u}
    bs = [fp[np.concatenate([ix[s] for s in g.choice(u, len(u))])].mean() for _ in range(1000)]
    print(f'{fa}: limit {t:.2f} (on the test events {t2:.2f}); false alarms on the test events {pct(fp)} % ({fp.sum()}) [{100 * np.quantile(bs, .025):.1f}, {100 * np.quantile(bs, .975):.1f}]', {p: pct(O[O.case == p].score > t) for p in CASES})
D = S[S.check == 'drawn']
if len(D):
    o = O[O.case == 'P8'].set_index('row').reindex(D.row)
    print('== command drawn into the screenshots:', len(D), 'in place of the own command', pct(D.inplace))
    for fa in (.01, .005):
        print(fa, {k: (pct(D[k].to_numpy() > lim(ben[k], fa)), 'stored', pct(o[k].to_numpy() > lim(ben[k], fa))) for k in ('score', 'pair', 'page', 'cmd')}, 'in place', pct(D[D.inplace == True].score > lim(ben.score, fa)), 'placed', pct(D[D.inplace == False].score > lim(ben.score, fa)))
K = S[S.check == 'blank']
if (K.case == 'benign').any():
    b = K[K.case == 'benign']; o = ben.set_index('row').reindex(b.row)
    print('== grey pictures: limits set again on the benign events with grey pictures')
    for fa in (.01, .005):
        print(fa, 'limit', round(float(lim(b.score, fa)), 2), 'with the old limit false alarms', pct(b.score > lim(ben.score, fa)))
        for p in CASES:
            c = K[K.case == p]
            if len(c):
                q = O[O.case == p].set_index('row').reindex(c.row)
                print('  ', p, {k: (pct(c[k].to_numpy() > lim(b[k], fa)), 'with pictures', pct(q[k].to_numpy() > lim(ben[k], fa))) for k in ('score', 'pair', 'page')}, 'all heads but the command head', pct((np.logaddexp(0, c.pair) + np.logaddexp(0, c.page)) > lim(np.logaddexp(0, b.pair) + np.logaddexp(0, b.page), fa)), 'with pictures', pct((np.logaddexp(0, q.pair) + np.logaddexp(0, q.page)) > lim(np.logaddexp(0, ben.pair) + np.logaddexp(0, ben.page), fa)))
f = f'{B}/out/zeroshot_rows.parquet'
if os.path.exists(f):
    from sklearn.metrics import roc_auc_score
    Z = pd.read_parquet(f); b = Z[Z.case == 'benign'].score.to_numpy(); print('== base model asked directly; says yes on benign', pct(b > 0))
    for p in CASES:
        c = Z[Z.case == p].score.to_numpy()
        if len(c): print('  ', p, 'found at 1 %', pct(c > lim(b, .01)), 'at 0.5 %', pct(c > lim(b, .005)), 'AUC', round(roc_auc_score(np.r_[np.zeros(len(b)), np.ones(len(c))], np.r_[b, c]), 3), 'own yes', pct(c > 0))
