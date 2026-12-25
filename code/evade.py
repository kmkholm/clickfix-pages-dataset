"""Do the simple methods survive a lure that was changed on purpose? Parts are only exchanged between existing records; nothing is run.
usage: evade.py <base> plain|hardened     (SEED=n for another draw, results then end in _s<n>)"""
import glob, hashlib, json, os, re, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf8')
B, MODE = sys.argv[1], sys.argv[2]
SEED = int(os.environ.get('SEED', 0))
if os.environ.get('LOW') and os.name == 'nt':        # run below the other jobs of the machine
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
SUF = f'_s{SEED}' if SEED else ''
t0, rng = time.time(), np.random.default_rng(SEED)
T = {}
for f in glob.glob(B + '/out/ocr/t.*.jsonl'):
    for l in open(f, encoding='utf8', errors='replace'):
        if l.endswith('}\n'):
            x = json.loads(l)
            T[x['id']] = x['text']
Z = np.load(B + '/out/' + os.environ.get('EMBED', 'embed.npz'))     # EMBED=<file>: another feature file (the same pictures first, new ones after them)
P = {i: k for k, i in enumerate(Z['id'].tolist())}
R50, BRIGHT = Z['r50'].astype(np.float32), Z['prop'][:, :3].mean(1)
TABLE = os.environ.get('TABLE', 'table')
d = pd.read_parquet(B + '/out/' + TABLE + '.parquet')
d = d[d.ok & d.before.isin(P) & d.after.isin(P) & d.before.isin(T) & d.after.isin(T)].reset_index(drop=True)
base = d.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:]))
d['test'] = np.where(d.y == 1, d.date >= '2026-07-01', base.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2) == 1)
seen = set(base[(d.y == 1) & ~d.test])
keep = ~((d.y == 1) & d.test & base.isin(seen))
d, base = d[keep].reset_index(drop=True), base[keep].to_numpy()
strip = lambda s: re.sub(r'\b[\w-]+(\s?\.\s?[\w-]+)+\b', ' ', s)


def mask(s):
    s = re.sub(r'[A-Za-z0-9+/=]{200,}', ' LONG ', s[:5000])
    return re.sub(r'[A-Za-z0-9+/=]{40,}', ' LONG ', re.sub(r'\d+', '0', re.sub(r'(?:https?://)?[\w-]+(\.[\w-]+)+', ' HOST ', s)))


V = dict(tb=d.before.map(T).map(strip).to_numpy(object), ta=d.after.map(T).map(strip).to_numpy(object), xb=d.before.map(P).to_numpy(), xa=d.after.map(P).to_numpy(), cm=d.command.fillna('').map(mask).to_numpy(object))
y, te = d.y.to_numpy(), d.test.to_numpy()
VERB = re.compile(r'powershell|pwsh|\biex\b|\birm\b|\biwr\b|invoke-|mshta|msiexec|rundll32|regsvr32|\bcurl\b|\bwget\b|\bbash\b|\bcmd\b|conhost|certutil|bitsadmin|osascript|start-process|\bsh\b|base64|wscript|cscript|\bpushd\b|net use|\\\\[\w.-]+\\|&\(|\bssh\b|\bfinger\b|nslookup|forfiles|explorer', re.I)
real = np.array([bool(VERB.search(c[:5000])) for c in d.command.fillna('')])       # the copied text is a command, not a number or an address
kind, dark = d.kind.to_numpy(), BRIGHT[V['xb']] < .2
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
installer = np.array([bool(GET.search(c)) for c in d.command.fillna('')]) & (y == 0)
print('install commands that download and run:', int((installer & ~te).sum()), 'training,', int((installer & te).sum()), 'test')
HUM = re.compile(r"not a robot|you are (a )?human|you.re (a )?human|verif|captcha|security of your connection|checking (if|your)|unusual (web )?traffic|security check", re.I)


WORD = re.compile(r'[A-Za-z0-9_]+|[^\sA-Za-z0-9_]')
LAST = {}
RAWC = d.command.fillna('').to_numpy(object)


def shown(text, own, new):
    """Page text in which the page's own command is replaced by another one, where the page shows it (best window of the same length,
    at least 60 % of the command's pieces found); returns the text as it was where the page does not show its command."""
    a, b = list(WORD.finditer(text)), [w.lower() for w in WORD.findall(strip(own))][:80]
    if len(b) < 3 or len(a) < 3:
        return text, False
    al, need, n = [m.group(0).lower() for m in a], {}, len(b)
    for w in b:
        need[w] = need.get(w, 0) + 1
    best, at = 0, 0
    for s0 in range(0, max(1, len(al) - min(n, len(al)) + 1)):
        have, hit = {}, 0
        for w in al[s0:s0 + n]:
            have[w] = have.get(w, 0) + 1
            hit += have[w] <= need.get(w, 0)
        if hit > best:
            best, at = hit, s0
    if best < max(3, .6 * n):
        return text, False
    end = a[min(at + n, len(a)) - 1].end()
    return text[:a[at].start()] + new + text[end:], True


def change(name, rows, half):
    """Return changed copies of the given lures; benign parts are drawn from the given half only."""
    W = {k: v[rows].copy() for k, v in V.items()}
    n = len(rows)
    if name in ('P1', 'P4', 'P5'):
        for c in (False, True):
            pool = np.where((kind == 'check') & (te == half) & (dark == c))[0]
            m = dark[rows] == c
            j = rng.choice(pool, m.sum())
            W['tb'][m], W['xb'][m] = V['tb'][j], V['xb'][j]
    if name in ('P2', 'P4', 'P5'):
        W['ta'], W['xa'] = W['tb'].copy(), W['xb'].copy()
    if name in ('P3', 'P5'):
        W['cm'] = V['cm'][rng.choice(np.where(installer & (te == half))[0], n)]
    if name in ('P7', 'P8'):
        j = rng.choice(np.where((kind == 'install') & (te == half))[0], n)
        for k in ('tb', 'xb', 'ta', 'xa'):
            W[k] = V[k][j]
    if name == 'P8':                                  # test only: the cloned install page shows the lure's command in place of its own
        for q in range(n):
            new, at = strip(RAWC[rows[q]])[:200], int(rng.integers(80, 300))
            for k in ('tb', 'ta'):
                W[k][q], g1 = shown(W[k][q], RAWC[j[q]], new)
                if not g1:
                    cut = W[k][q].find(' ', min(at, len(W[k][q])))
                    cut = len(W[k][q]) if cut < 0 else cut
                    W[k][q] = W[k][q][:cut] + ' ' + new + ' ' + W[k][q][cut:]
    if name == 'P6':
        for k in ('tb', 'ta'):
            W[k] = np.array([' '.join(w for w in re.findall(r'\w\w+', s.lower()) if w not in TELL) for s in W[k]], object)
    return W


class Text:
    def __init__(s, key, char=False):
        s.k, s.c = key, char

    def fit(s, W, y):
        s.v = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True) if s.c else TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
        s.m = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(s.v.fit_transform(W[s.k]), y)
        return s

    def score(s, W):
        return s.m.decision_function(s.v.transform(W[s.k]))


class Picture:
    def __init__(s, key):
        s.k = key

    def fit(s, W, y):
        s.m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=300, class_weight='balanced')).fit(R50[W[s.k]], y)
        return s

    def score(s, W):
        return s.m.decision_function(R50[W[s.k]])


parts = lambda: [Text('tb'), Text('ta'), Picture('xb'), Picture('xa'), Text('cm', True)]
tr = np.where(~te)[0]
TELL = set()
probe = [Text('tb').fit({'tb': V['tb'][tr]}, y[tr]), Text('ta').fit({'ta': V['ta'][tr]}, y[tr])]
for q in probe:
    names, w = np.array(q.v.get_feature_names_out()), q.m.coef_[0]
    single = np.array([' ' not in z for z in names])
    TELL |= set(names[single][np.argsort(-w[single])[:40]])
TR, YT, GT = {k: v[tr] for k, v in V.items()}, y[tr], base[tr]
if MODE == 'hardened':  # every training lure once more, changed in one of the ways, benign parts from the training half
    L = np.where(~te & (y == 1))[0]
    way = rng.choice(['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7'], len(L))
    extra = [(change(p, L[way == p], False), base[L[way == p]]) for p in np.unique(way)]
    TR = {k: np.concatenate([TR[k]] + [e[0][k] for e in extra]) for k in TR}
    YT, GT = np.concatenate([YT, np.ones(len(L), int)]), np.concatenate([GT] + [e[1] for e in extra])
n = len(YT)
C = np.zeros((n, 5))
for a, b in GroupKFold(3).split(np.arange(n), YT, GT):
    A, Q = {k: v[a] for k, v in TR.items()}, {k: v[b] for k, v in TR.items()}
    C[b] = np.column_stack([m.fit(A, YT[a]).score(Q) for m in parts()])
join = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')).fit(C, YT)
F = [m.fit(TR, YT) for m in parts()]
thr = np.quantile(join.decision_function(C)[YT == 0], .99, method='higher')
raw = lambda W: join.decision_function(np.column_stack([m.score(W) for m in F]))
judge = lambda W: raw(W) > thr
rule = lambda W: np.array([bool(HUM.search(b)) and bool(c.strip()) for b, c in zip(W['tb'], W['cm'])])
print(f'{MODE}: trained on {n} pages, {time.time() - t0:.0f} s; weights of before text, after text, before picture, after picture, command:', join[-1].coef_[0].round(2))
neg = np.where(te & (y == 0))[0]
N = {k: v[neg] for k, v in V.items()}
sn = raw(N)
jn, rn = sn > thr, rule(N)
t1 = np.quantile(sn, .99, method='higher')
print(f'false alarms on {len(neg)} benign test pages: joined {jn.mean():.4f}, rule {rn.mean():.4f}, together {(jn | rn).mean():.4f} |', {k: f'{(jn | rn)[kind[neg] == k].sum()}/{(kind[neg] == k).sum()}' for k in np.unique(kind[neg])})
rows = np.where(te & (y == 1))[0]
rc = real[rows]
print('later lures', len(rows), '| with a real command', int(rc.sum()))
OUT, KEEP = {}, []
for p in (sys.argv[3].split(',') if len(sys.argv) > 3 else ('unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8')):
    W = {k: v[rows] for k, v in V.items()} if p == 'unchanged' else change(p, rows, True)
    sc = raw(W)
    a, b = sc > thr, rule(W)
    OUT[p] = dict(joined=a.mean(), rule=b.mean(), together=(a | b).mean(), at_1pc_of_test=(sc > t1).mean(), real_together=(a | b)[rc].mean(), real_at_1pc=(sc > t1)[rc].mean())
    KEEP.append(pd.DataFrame(dict(case=p, row=rows, score=sc, rule=b, real=rc)))
    print(f'{p:10s} joined {a.mean():.3f}   rule {b.mean():.3f}   together {(a | b).mean():.3f}   at 1 % of test {(sc > t1).mean():.3f}   | real commands only: together {(a | b)[rc].mean():.3f}   at 1 % of test {(sc > t1)[rc].mean():.3f}', flush=True)
if os.environ.get('EXTRA'):                 # rows of another file (extra benign pages, never trained on) scored with the fitted readers and join
    e = pd.read_parquet(os.environ['EXTRA'])
    We = dict(tb=e.before.map(T).map(strip).to_numpy(object), ta=e.after.map(T).map(strip).to_numpy(object), xb=e.before.map(P).to_numpy(), xa=e.after.map(P).to_numpy(), cm=e.command.fillna('').map(mask).to_numpy(object))
    pd.DataFrame(dict(row=e.row.to_numpy(), score=raw(We))).to_parquet(f'{B}/out/evade_{MODE}_{TABLE}{SUF}_extra.parquet')
    print('extra rows scored:', len(e))
W = {k: v[rows] for k, v in V.items()}
a, nohum = judge(W), ~np.array([bool(HUM.search(s)) for s in W['tb']])
print(f'real later lures with no human check on the page: {nohum.sum()}, joined finds {a[nohum].mean():.3f}')
json.dump(OUT, open(f'{B}/out/evade_{MODE}{"" if TABLE == "table" else "_" + TABLE}{SUF}.json', 'w'), indent=1, default=float)
KEEP.append(pd.DataFrame(dict(case='benign', row=neg, score=sn, rule=rn, real=real[neg])))
pd.concat(KEEP).to_parquet(f'{B}/out/evade_{MODE}_{TABLE}{SUF}_rows.parquet')
print(f'{time.time() - t0:.0f} s')
