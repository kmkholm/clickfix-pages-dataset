"""Stronger simple rivals for the changed lures: each reader alone, the larger of the page and command scores,
and trees over the five reader scores (a join that can say "either one is enough"). Same split, same changes as code/evade.py.
usage: rivals2.py <base>     (table chosen by the TABLE variable; SEED=n for another draw, results then end in _s<n>; MODES=hardened to skip the plain run)"""
import glob, hashlib, json, os, re, sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf8')
B, TABLE = sys.argv[1], os.environ.get('TABLE', 'table')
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
real = np.array([bool(VERB.search(c[:5000])) for c in d.command.fillna('')])
kind, dark = d.kind.to_numpy(), BRIGHT[V['xb']] < .2
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
installer = np.array([bool(GET.search(c)) for c in d.command.fillna('')]) & (y == 0)
TELL = set()
HUM = re.compile(r"not a robot|you are (a )?human|you.re (a )?human|verif|captcha|security of your connection|checking (if|your)|unusual (web )?traffic|security check", re.I)
rule = lambda W: np.array([bool(HUM.search(b)) and bool(c.strip()) for b, c in zip(W['tb'], W['cm'])])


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
for q in [Text('tb').fit({'tb': V['tb'][tr]}, y[tr]), Text('ta').fit({'ta': V['ta'][tr]}, y[tr])]:
    names, w = np.array(q.v.get_feature_names_out()), q.m.coef_[0]
    single = np.array([' ' not in z for z in names])
    TELL |= set(names[single][np.argsort(-w[single])[:40]])
neg = np.where(te & (y == 0))[0]
rows = np.where(te & (y == 1))[0]
rc = real[rows]
N = {k: v[neg] for k, v in V.items()}
CASES = ('unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8')
OUT = {}
for mode in os.environ.get('MODES', 'plain,hardened').split(','):
    TR, YT, GT = {k: v[tr] for k, v in V.items()}, y[tr], base[tr]
    if mode == 'hardened':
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
    F = [m.fit(TR, YT) for m in parts()]
    mu, sd = C.mean(0), C.std(0) + 1e-9
    trees = lgb.LGBMClassifier(n_estimators=200, learning_rate=.05, num_leaves=8, min_child_samples=20, subsample=.8, subsample_freq=1, colsample_bytree=.8, class_weight='balanced', verbose=-1, random_state=SEED).fit(C, YT)
    S = lambda W: np.column_stack([m.score(W) for m in F])
    rivals = {'command reader alone': lambda X: X[:, 4], 'page readers (mean of four)': lambda X: ((X - mu) / sd)[:, :4].mean(1), 'larger of page and command': lambda X: np.maximum(((X - mu) / sd)[:, :4].mean(1), ((X - mu) / sd)[:, 4]), 'trees over the five scores': lambda X: trees.predict_proba(X)[:, 1]}
    XN = S(N)
    KEEP = [pd.DataFrame(dict(case='benign', row=neg, real=real[neg], rule=rule(N), **{k: f(XN) for k, f in rivals.items()}))]
    cut = {k: np.quantile(f(XN), .99, method='higher') for k, f in rivals.items()}
    print(f'\n{mode} ({TABLE}): found at 1 % false alarms of the {len(neg)} benign test pages, real commands only ({int(rc.sum())} lures); {time.time() - t0:.0f} s')
    print(f'{"":30s}' + ''.join(f'{c:>10s}' for c in CASES) + '   worst')
    R = {k: [] for k in rivals}
    for p in CASES:
        W = {k: v[rows] for k, v in V.items()} if p == 'unchanged' else change(p, rows, True)
        X = S(W)
        KEEP.append(pd.DataFrame(dict(case=p, row=rows, real=rc, rule=rule(W), **{k: f(X) for k, f in rivals.items()})))
        for k, f in rivals.items():
            R[k].append(float((f(X) > cut[k])[rc].mean()))
    for k in rivals:
        print(f'{k:30s}' + ''.join(f'{v:10.3f}' for v in R[k]) + f'   {min(R[k]):.3f}')
    OUT[mode] = R
    if os.environ.get('EXTRA'):             # rows of another file (extra benign pages, never trained on) scored with the fitted readers and joins
        e = pd.read_parquet(os.environ['EXTRA'])
        We = dict(tb=e.before.map(T).map(strip).to_numpy(object), ta=e.after.map(T).map(strip).to_numpy(object), xb=e.before.map(P).to_numpy(), xa=e.after.map(P).to_numpy(), cm=e.command.fillna('').map(mask).to_numpy(object))
        XE = S(We)
        pd.DataFrame(dict(row=e.row.to_numpy(), **{k: f(XE) for k, f in rivals.items()})).to_parquet(f'{B}/out/rivals2_{mode}_{TABLE}{SUF}_extra.parquet')
        print('extra rows scored:', len(e))
    pd.concat(KEEP).to_parquet(f'{B}/out/rivals2_{mode}_{TABLE}{SUF}_rows.parquet')
json.dump(OUT, open(f'{B}/out/rivals2_{TABLE}{SUF}.json', 'w'), indent=1)
print(f'{time.time() - t0:.0f} s')
