"""One time: the character channel as fitted on the training texts, and the list of test events that are replayed through the browser. Reading only.
usage: export_live.py <base> <name> <events per case>"""
import sys, os, json, time
import numpy as np, pandas as pd, joblib
B, NAME, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.time()
os.environ['TABLE'] = 'table3'
src = open(f'{B}/code/pastegate_vl.py', encoding='utf8').read().split('# ---------- model')[0]
sys.argv = ['pastegate_vl.py', B, NAME, '0', '0', '1', 'load']
G = {'__name__': 'pastegate_vl'}
exec(compile(src, 'pastegate_vl.py', 'exec'), G)
os.path.exists(f'{B}/live/char_channel.joblib') or joblib.dump(G['tfv'], f'{B}/live/char_channel.joblib', compress=3)
raw, V, te, y, change, take, erng = (G[k] for k in ('raw', 'V', 'te', 'y', 'change', 'take', 'erng'))
old = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
rows = np.where(te & (y == 1) & G['real'])[0]
assert (old[old.case == 'unchanged'].row.to_numpy() == rows).all()
back = {}                               # the list names the row that a command comes from; the commands themselves stay in the table
for k, c in enumerate(V['cm']):
    back.setdefault(c, k)
pick = np.unique(np.linspace(0, len(rows) - 1, N).astype(int))
L = []
def add(case, W, k, r, cmd):
    s = old[(old.case == case)].set_index('row').loc[r]
    L.append(dict(case=case, row=int(r), before=W['ib'][k], after=W['ia'][k], command_row=int(cmd), score=float(s.score), pair=float(s.pair), page=float(s.page), cmd_logit=float(s.cmd)))
W = take(rows)
for k in pick:
    add('unchanged', W, k, rows[k], rows[k])
for p in G['WAYS']:                    # the stored run drew P1 to P7 in this order: the same draws give the same pages
    W = change(p, rows, te, erng)
    if p in ('P5', 'P7'):
        for k in pick:
            add(p, W, k, rows[k], back[W['cm'][k]] if p == 'P5' else rows[k])
neg = old[old.case == 'benign'].row.to_numpy()
W = take(neg)
for k in np.unique(np.linspace(0, len(neg) - 1, N).astype(int)):
    add('benign', W, k, neg[k], neg[k])
for x in L:
    x['before'], x['after'] = [next(f'{B}/data/{f}/{i}.webp' for f in ('shots_benign', 'shots') if os.path.exists(f'{B}/data/{f}/{i}.webp')) for i in (x['before'], x['after'])]
json.dump(L, open(f'{B}/live/replay_list.json', 'w', encoding='utf8'), ensure_ascii=False)
print(len(L), 'events', pd.Series([x['case'] for x in L]).value_counts().to_dict(), f'{time.time() - t0:.0f} s')
