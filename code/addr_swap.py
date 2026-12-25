"""Address replacement control for PasteGate-VL (saved weights of a trained run, reading only, no training).
The download address in the copied command of every later lure is replaced, the cloned install page that shows the command (P8) is
built again with the same pages and positions as in the stored run, and the event is scored.
Three replacements: a GitLab raw address, a GitHub raw address, the host of a tool whose installer is a benign training row.
Nothing in the data is run; commands are handled as text.
usage: addr_swap.py <base> <name> prep      (commands only, no model: counts and examples)
       addr_swap.py <base> <name> [smoke]   (scores; writes out/pastegate_<name>_addrswap.parquet and .json)"""
import collections, hashlib, json, os, re, sys, time
import numpy as np, pandas as pd

B, NAME = sys.argv[1], sys.argv[2]
PREP, SMOKE = 'prep' in sys.argv, 'smoke' in sys.argv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from addr import hosts, swap

d = pd.read_parquet(f'{B}/out/rows_table3.parquet')
raw0 = d.command.fillna('').to_numpy(object)
old = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
rows = old[old.case == 'unchanged'].row.to_numpy()
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
bt = np.where((d.y.to_numpy() == 0) & ~d.test.to_numpy() & np.array([bool(GET.search(c)) for c in raw0]))[0]
cnt = collections.Counter(h for i in bt for h in set(hosts(raw0[i])))
TOOLS = sorted(h for h, k in cnt.items() if k >= 2 and not re.fullmatch(r'[\d.]+', h) and 'github' not in h and 'gitlab' not in h and h != 'localhost')
WORDS = ['amber', 'roza', 'mint', 'delta', 'nova', 'kite', 'pine', 'onyx', 'lumen', 'tidal', 'cedar', 'ember']
hx = lambda s, k: hashlib.md5((k + s).encode('utf8', 'replace')).hexdigest()


def variants(c):
    a, b, t = hx(c, 'a'), hx(c, 'b'), hx(c, 't')
    acct = WORDS[int(a[:4], 16) % len(WORDS)] + '-' + a[4:10]
    proj = f'{b[:8]}-{b[8:12]}-{b[12:16]}-{b[16:20]}-{b[20:32]}'
    tail = '/' + f'{t[:8]}-{t[8:12]}-{t[12:16]}'
    return {'gitlab': (f'gitlab.com/{acct}/{proj}/-/raw/main', tail), 'github': (f'raw.githubusercontent.com/{acct}/{proj}/main', tail),
            'tool': (TOOLS[int(t[16:24], 16) % len(TOOLS)], '')}


NAMES = ['gitlab', 'github', 'tool']
NEW = {v: raw0.copy() for v in NAMES}
nsw = np.zeros(len(rows), int)
for q, r in enumerate(rows):
    for v, (new, tail) in variants(raw0[r]).items():
        NEW[v][r], k = swap(raw0[r], new, tail)
    nsw[q] = k
idx = np.where(nsw > 0)[0]
print(f'later lures with a command: {len(rows)}; an address could be read and was replaced in {len(idx)}; benign training installers {len(bt)}, hosts of known tools used {len(TOOLS)}', flush=True)
if PREP:
    print('tools:', TOOLS)
    sh = lambda s: re.sub(r'\s+', ' ', s)[:150]
    for q in list(idx[::230]) + list(np.where(nsw > 1)[0][:3]):
        print(f'--- row {rows[q]} ({nsw[q]} address(es))\n   as found: {sh(raw0[rows[q]])}')
        for v in NAMES:
            print(f'   {v:7s}: {sh(NEW[v][rows[q]])}')
    print('not replaced, examples:', [re.sub(r"\s+", " ", raw0[rows[q]])[:90] for q in np.where(nsw == 0)[0][::60]])
    print('addresses per command:', dict(collections.Counter(nsw.tolist())))
    q3 = np.where(nsw == 2)[0]
    for z in (q3[:1].tolist() + q3[-1:].tolist()):
        print('two addresses, whole command as found:', re.sub(r'\s+', ' ', raw0[rows[z]])[:700]); print('   tool:', re.sub(r'\s+', ' ', NEW['tool'][rows[z]])[:700])
    j = [q for q in range(len(rows)) if re.search(r"\+\s*['\"]", raw0[rows[q]][:200]) and nsw[q]]
    print('joined strings and still replaced:', len(j), [re.sub(r'\s+', ' ', NEW['tool'][rows[q]])[:170] for q in j[:3]])
    sys.exit()

# ---------- the model as trained (data, cases and network of code/pastegate_vl.py; the saved weights are read, nothing is trained)
t0 = time.time()
os.environ['TABLE'] = 'table3'
src = open(f'{B}/code/pastegate_vl.py', encoding='utf8').read().split("if os.environ.get('EXTRA'):")[0]
sys.argv = ['pastegate_vl.py', B, NAME, '0', '0', '1', 'load']
G = {'__name__': 'pastegate_vl'}
exec(compile(src, 'pastegate_vl.py', 'exec'), G)
assert (G['raw'] == raw0).all() and (np.where(G['te'] & (G['y'] == 1) & G['real'])[0] == rows).all(), 'rows differ from the stored run'
change, score, V, erng, te, LAST = G['change'], G['score'], G['V'], G['erng'], G['te'], G['LAST']
for p in G['WAYS']:                                  # the stored run drew P1 to P7 before P8: the same draws are made, so P8 gets the same pages and positions
    change(p, rows, te, erng)
state = erng.bit_generator.state
W8 = change('P8', rows, te, erng)
st8 = old[old.case == 'P8'].set_index('row').reindex(rows)
assert (LAST['shown'] == st8.shown.to_numpy().astype(bool)).all(), 'P8 was not built as in the stored run'
ben = old[old.case == 'benign']
lim = lambda s, fa: np.sort(s)[::-1][int(np.floor(fa * len(s)))]
sub = lambda W, i: {k: v[i] for k, v in W.items()}
chk = idx[::40] if SMOKE else idx[::10]
h, c, q = score(sub(W8, chk))
s0 = st8.score.to_numpy()[chk]
print(f'check of the loaded weights on {len(chk)} stored P8 rows: largest difference of the score {np.abs(h - s0).max():.3f}, median {np.median(np.abs(h - s0)):.3f}; '
      f'same side of the 1 % limit in {((h > lim(ben.score.to_numpy(), .01)) == (s0 > lim(ben.score.to_numpy(), .01))).mean():.3f}; {time.time() - t0:.0f} s', flush=True)
use = idx[:24] if SMOKE else idx
KEEP, OUT = [], dict(name=NAME, lures=int(len(rows)), replaced=int(len(idx)), scored=int(len(use)), tools=TOOLS, rows={})
cm0, cw0 = V['cm'].copy(), V['cw'].copy()
for v in NAMES:
    G['raw'] = NEW[v]
    V['cm'][rows] = np.array([G['cut'](G['short'](x)) for x in NEW[v][rows]], object)
    V['cw'][rows] = np.array([G['short'](x).lower() for x in NEW[v][rows]], object)
    erng.bit_generator.state = state
    W = change('P8', rows, te, erng)
    G['raw'], V['cm'], V['cw'] = raw0, cm0.copy(), cw0.copy()
    G['V'] = V
    ts = time.time()
    h, c, q = score(sub(W, use))
    KEEP.append(pd.DataFrame(dict(case='P8', swap=v, row=rows[use], score=h, cons=c, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2], command=NEW[v][rows[use]])))
    pd.concat(KEEP).to_parquet(f'{B}/out/pastegate_{NAME}_addrswap{"_smoke" if SMOKE else ""}.parquet')
    o = st8.iloc[use]
    R = {}
    for fa in (.01, .005):
        R[f'at_{fa}'] = dict(found=float((h > lim(ben.score.to_numpy(), fa)).mean()), as_found=float((o.score.to_numpy() > lim(ben.score.to_numpy(), fa)).mean()),
                             **{k: float((q[:, j] > lim(ben[k].to_numpy(), fa)).mean()) for j, k in enumerate(('pair', 'page', 'cmd'))},
                             **{k + '_as_found': float((o[k].to_numpy() > lim(ben[k].to_numpy(), fa)).mean()) for k in ('pair', 'page', 'cmd')})
    OUT['rows'][v] = R
    a = R['at_0.01']
    print(f"{v:7s} P8, {len(use)} lures: found at 1 % {a['found']:.3f} (as found {a['as_found']:.3f})   at 0.5 % {R['at_0.005']['found']:.3f} (as found {R['at_0.005']['as_found']:.3f})   "
          f"judges alone at 1 %: pair {a['pair']:.3f} ({a['pair_as_found']:.3f}), command {a['cmd']:.3f} ({a['cmd_as_found']:.3f}), page {a['page']:.3f}   {(time.time() - ts) / len(use):.2f} s a page, {time.time() - t0:.0f} s", flush=True)
json.dump(OUT, open(f'{B}/out/pastegate_{NAME}_addrswap{"_smoke" if SMOKE else ""}.json', 'w'), indent=1)
print(f'{time.time() - t0:.0f} s')
