"""Other simple joins on the saved scores, brightness of the two sources, and rivals that see the command alone."""
import re, sys, warnings
import lightgbm as lgb, numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf8')
B = sys.argv[1]
d = pd.read_parquet(B + '/out/main_scores.parquet').reset_index(drop=True)
Z = np.load(B + '/out/embed.npz')
P = {i: k for k, i in enumerate(Z['id'].tolist())}
te, y = d.test.to_numpy(), d.y.to_numpy()
tr = ~te
d['bright'] = Z['prop'][d.before.map(P)][:, :3].mean(1)
print('dark pictures before the click (mean brightness under 0.2)')
sys.argv[2] == 'page' and print(d.assign(dark=d.bright < .2).groupby(['kind', 'test']).dark.agg(['mean', 'sum', 'size']).round(3))


def rep(n, s, m=None, a=None):
    m, a = te if m is None else m, tr if a is None else a
    t = np.quantile(s[a & (y == 0)], .99, method='higher')
    t1 = np.quantile(s[m & (y == 0)], .99, method='higher')
    p, q = s[m & (y == 1)], s[m & (y == 0)]
    print(f'{n:44s} found {(p > t).mean():.3f}  false alarms {(q > t).mean():.3f}  AUC {roc_auc_score(y[m], s[m]):.3f} | at 1 % of test {(p > t1).mean():.3f}')


g = lambda k: d['s:' + k].to_numpy()
sd = lambda s: (s - s[tr & (y == 0)].mean()) / s[tr & (y == 0)].std()
tree = lambda n=200, l=15: lgb.LGBMClassifier(n_estimators=n, num_leaves=l, learning_rate=.05, class_weight='balanced', verbose=-1, n_jobs=2)
BF = ['text before', 'image before: ResNet-50', 'image before: EfficientNet-B0']
top, X = np.max([sd(g(k)) for k in BF], 0), np.column_stack([g(k) for k in BF])
if sys.argv[2] == 'page':
    print('--- before the click')
    rep('joined by a linear layer (as measured)', g('joined, before the click'))
    rep('highest of text and both images', top)
    rep('mean of text and both images', np.mean([sd(g(k)) for k in BF], 0))
    rep('trees over the three scores', tree(100, 7).fit(X[tr], y[tr]).predict_proba(X)[:, 1])
    light = d.bright.to_numpy() >= .2
    rep('linear layer, dark pictures left out', g('joined, before the click'), te & light)
    rep('highest score, dark pictures left out', top, te & light)
    sys.exit()

print('--- the command alone, against install commands only')
c = d.command.fillna('').str[:5000].to_numpy()  # 13 commands are longer, one has 316,820 characters
has = np.array([len(x) > 0 for x in c])
if sys.argv[2] == 'real':  # records whose copied text is a command; benign pages keep every copied text
    has &= pd.read_parquet(B + '/out/is_command.parquet').is_command.to_numpy() | (y == 0)
a, b = tr & has, te & has
print('train', int((a & (y == 1)).sum()), int((a & (y == 0)).sum()), 'test', int((b & (y == 1)).sum()), int((b & (y == 0)).sum()), '| distinct later commands', len(set(c[b & (y == 1)])))
WORDS = ['powershell', 'iex|invoke-expression', 'irm|iwr|invoke-', 'hidden|-w h|-wi', '-enc|frombase64', 'mshta', 'msiexec', 'cmd', 'curl', r'bash|sh\b', 'https?://', '#|captcha|verif|robot']
mask = lambda s: re.sub(r'[A-Za-z0-9+/=]{40,}', ' LONG ', re.sub(r'\d+', '0', re.sub(r'(?:https?://)?[\w-]+(\.[\w-]+)+', ' HOST ', re.sub(r'[A-Za-z0-9+/=]{200,}', ' LONG ', s))))
m = np.array([mask(x) for x in c])


def hand(x):
    n = max(len(x), 1)
    return [len(x), x.count(' '), sum(k.isdigit() for k in x) / n, sum(k.isupper() for k in x) / n, sum(not k.isalnum() for k in x) / n, sum(ord(k) > 127 for k in x), x.count('\n')] + [int(bool(re.search(w, x, re.I))) for w in WORDS]


H = np.array([hand(x) for x in c], float)


def cross(fit):
    s = np.full(len(d), np.nan)
    i, j = np.where(a)[0], np.where(b)[0]
    s[j] = fit(i, j)
    for p, q in StratifiedKFold(5, shuffle=True, random_state=0).split(i, y[i]):
        s[i[q]] = fit(i[p], i[q])
    return s


# word pieces are counted once on the training commands (no labels are used for that)
v1 = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2, max_features=60000, sublinear_tf=True).fit(m[a])
v2 = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=1000, sublinear_tf=True).fit(m[a])
N1, N2 = v1.transform(m), hstack([v2.transform(m), csr_matrix(H)]).tocsr()


def ngrams(i, j):
    return LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(N1[i], y[i]).decision_function(N1[j])


def both(i, j):
    return tree(120).fit(N2[i], y[i]).predict_proba(N2[j])[:, 1]


S = {'n-grams, linear': cross(ngrams), 'hand features, trees': cross(lambda i, j: tree().fit(H[i], y[i]).predict_proba(H[j])[:, 1]), 'n-grams and hand features, trees': cross(both)}
new = has & te & (y == 1) & ~np.isin(m, m[has & tr & (y == 1)])
print('later commands whose masked shape was never seen in training:', int(new.sum()))
for n, s in S.items():
    rep(n, s, b, a)
s = S['n-grams and hand features, trees']
q = b & (y == 1)
hit = s > np.quantile(s[a & (y == 0)], .99, method='higher')
print('found by month', pd.Series(hit[q]).groupby(d.date[q].str[:7].to_numpy()).mean().round(3).to_dict())
for n, s0 in S.items():
    t0 = np.quantile(s0[b & (y == 0)], .99, method='higher')
    print(f'at 1 % of test, unseen shapes only: {n:36s} {(s0[new] > t0).mean():.3f}', '| by month', pd.Series(s0[q] > t0).groupby(d.date[q].str[:7].to_numpy()).mean().round(2).to_dict())
print('most common shapes among the missed:')
for v, k in pd.Series(m[q & ~hit]).value_counts().head(8).items():
    print('   ', k, '|', v[:110].replace('\n', ' '))
print('benign commands that raise an alarm:', [x[:70] for x in c[b & (y == 0) & hit][:6]])
