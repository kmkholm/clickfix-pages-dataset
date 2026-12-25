"""Deciding before the click, with the colour of the page held equal: dark lures against dark genuine checks, light against light."""
import glob, hashlib, json, re, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf8')
B, CUT = sys.argv[1], '2026-07-01'
t0 = time.time()
d = pd.read_parquet(B + '/out/table.parquet').drop(columns=['command', 'title'])
T = {}
for f in glob.glob(B + '/out/ocr/t.*.jsonl'):
    for l in open(f, encoding='utf8', errors='replace'):
        if l.endswith('}\n'):
            x = json.loads(l)
            T[x['id']] = x['text']
Z = np.load(B + '/out/embed.npz')
P = {i: k for k, i in enumerate(Z['id'].tolist())}
d = d[d.ok & d.before.isin(P) & d.before.isin(T)].reset_index(drop=True)
base = d.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:]))
d['test'] = np.where(d.y == 1, d.date >= CUT, base.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2) == 1)   # the same halves as before
seen = set(base[(d.y == 1) & ~d.test])
keep = ~((d.y == 1) & d.test & base.isin(seen))
d, base = d[keep].reset_index(drop=True), base[keep].to_numpy()
d['tb'] = d.before.map(T).map(lambda s: re.sub(r'\b[\w-]+(\s?\.\s?[\w-]+)+\b', ' ', s))
ib = d.before.map(P).to_numpy()
d['dark'] = Z['prop'][ib, :3].mean(1) < .2
print(d.groupby(['kind', 'dark', 'test']).size().unstack(fill_value=0))
y, te, tr, dark = d.y.to_numpy(), d.test.to_numpy(), ~d.test.to_numpy(), d.dark.to_numpy()
chk = (d.kind == 'check').to_numpy()
# lures and benign pages of each colour weigh the same in training, so the colour itself says nothing
w = np.zeros(len(d))
for a in (0, 1):
    for c in (False, True):
        m = tr & (y == a) & (dark == c)
        w[m] = 1 / max(m.sum(), 1)
w *= tr.sum() / w.sum()


def text(a, b):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
    s = d.tb.to_numpy()
    return LogisticRegression(C=10, max_iter=300).fit(v.fit_transform(s[a]), y[a], sample_weight=w[a]).decision_function(v.transform(s[b]))


def dense(X):
    def go(a, b):
        z = StandardScaler().fit(X[a])
        return LogisticRegression(C=.01, max_iter=300).fit(z.transform(X[a]), y[a], sample_weight=w[a]).decision_function(z.transform(X[b]))
    return go


M = {'text of the page': text, 'ResNet-50': dense(Z['r50'][ib].astype(np.float32)), 'EfficientNet-B0': dense(Z['eb0'][ib].astype(np.float32)),
     'ResNet-50, letters blurred away': dense(Z['r50blur'][ib].astype(np.float32)), 'image properties only (bias test)': dense(Z['prop'][ib, :-2])}
at, ae = np.where(tr)[0], np.where(te)[0]
S = {}
for k, go in M.items():
    s = np.full(len(d), np.nan)
    s[ae] = go(at, ae)
    for a, b in GroupKFold(4).split(at, y[at], base[at]):
        s[at[b]] = go(at[a], at[b])
    S[k] = s
    print(k, f'{time.time() - t0:.0f} s', flush=True)
sd = lambda s: (s - s[tr & (y == 0)].mean()) / s[tr & (y == 0)].std()
three = ['text of the page', 'ResNet-50', 'EfficientNet-B0']
S['joined: mean of the three'] = np.mean([sd(S[k]) for k in three], 0)
X = np.column_stack([S[k] for k in three])
S['joined: linear layer'] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr], logisticregression__sample_weight=w[tr]).decision_function(X)
G = {'all pages': np.ones(len(d), bool), 'lures and genuine checks, light': (y == 1) & ~dark | chk & ~dark, 'lures and genuine checks, dark': (y == 1) & dark | chk & dark,
     'copies of the Cloudflare wording, dark': d.tb.str.contains('performing security verification', case=False).to_numpy() & dark}
R = []
for g, m in G.items():
    p, n = te & m & (y == 1), te & m & (y == 0)
    if not p.any() or n.sum() < 20:
        print(f"\n## {g}: too few pages ({p.sum()} lures, {n.sum()} benign)")
        continue
    print(f'\n## {g}: {p.sum()} later lures, {n.sum()} benign test pages\n{"":38s} found  false alarms  AUC | found at 1 % of these test pages')
    for k, s in S.items():
        t = np.quantile(s[tr & (y == 0)], .99, method='higher')
        t1 = np.quantile(s[n], .99, method='higher')
        r = dict(group=g, model=k, found=(s[p] > t).mean(), false=(s[n] > t).mean(), auc=roc_auc_score(y[p | n], s[p | n]), at1=(s[p] > t1).mean())
        R.append(r)
        print(f"{k:38s} {r['found']:.3f}   {r['false']:.3f}        {r['auc']:.3f} | {r['at1']:.3f}")
for k in ('joined: mean of the three', 'joined: linear layer'):
    h = S[k] > np.quantile(S[k][tr & (y == 0)], .99, method='higher')
    q = te & (y == 1)
    print(k, 'by month', pd.Series(h[q]).groupby(d.date[q].str[:7].to_numpy()).mean().round(3).to_dict())
json.dump(R, open(B + '/out/before.json', 'w'), indent=1, default=float)
d.assign(**{'s:' + k: v for k, v in S.items()}).to_parquet(B + '/out/before_scores.parquet')
print(f'{time.time() - t0:.0f} s')
