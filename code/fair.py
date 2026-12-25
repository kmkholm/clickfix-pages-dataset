"""One table of all methods under the fair protocol: false alarms are counted on the benign test rows that copied a text
(a paste gate is asked only then); found = share of later lures with a real command above the limit, per case; worst = worst case.
usage: fair.py <base> <table> <PasteGate run names, comma separated>"""
import os, re, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
sys.stdout.reconfigure(encoding='utf8')
B, TABLE, NAMES = sys.argv[1], sys.argv[2], [n for n in sys.argv[3].split(',') if n]
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']       # P8 is in the newer result files only
R = pd.read_parquet(f'{B}/out/rows_{TABLE}.parquet')
cmd = R.command.fillna('')
copied = cmd.str.strip().ne('').to_numpy()
OUT = []


def table(name, t, col):
    b = t[t.case == 'benign']
    s = b[col].to_numpy()[copied[b.row.to_numpy()]]
    for fa in (.01, .005):
        th = np.sort(s)[::-1][int(np.floor(fa * len(s)))]
        v = [float((t[(t.case == c) & t.real.astype(bool)][col].to_numpy() > th).mean()) if (t.case == c).any() else np.nan for c in C]
        OUT.append([name, f'{fa:.1%}'] + [round(100 * x, 1) for x in v] + [round(100 * np.nanmin(v), 1), len(s), int(((t.case == 'P7') & t.real.astype(bool)).sum())])


for f, cols in ((f'rivals2_plain_{TABLE}_rows', ['command reader alone']), (f'evade_hardened_{TABLE}_rows', ['score']),
                (f'rivals2_hardened_{TABLE}_rows', ['larger of page and command', 'trees over the five scores'])):
    p = f'{B}/out/{f}.parquet'
    if os.path.exists(p):
        t = pd.read_parquet(p)
        for c in cols:
            table({'score': 'linear join of five readers, trained on changed lures', 'command reader alone': 'command reader alone (site hidden)'}.get(c, c + ', trained on changed lures'), t, c)

# command reader with the download site visible (the vision-language version also sees the site)
VERB = re.compile(r'powershell|pwsh|\biex\b|\birm\b|\biwr\b|invoke-|mshta|msiexec|rundll32|regsvr32|\bcurl\b|\bwget\b|\bbash\b|\bcmd\b|conhost|certutil|bitsadmin|osascript|start-process|\bsh\b|base64|wscript|cscript|\bpushd\b|net use|\\\\[\w.-]+\\|&\(|\bssh\b|\bfinger\b|nslookup|forfiles|explorer', re.I)
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
te, y = R.test.to_numpy(), R.y.to_numpy()
real = cmd.map(lambda s: bool(VERB.search(s[:5000]))).to_numpy()
X = cmd.str[:5000].str.lower()
v = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True)
m = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(v.fit_transform(X[~te]), y[~te])
s = np.full(len(R), np.nan)
s[te] = m.decision_function(v.transform(X[te]))
ben, lure = te & (y == 0) & copied, te & (y == 1) & real
inst = te & (y == 0) & cmd.map(lambda c: bool(GET.search(c))).to_numpy()          # P3 and P5 put a benign installer command on the lure page
for fa in (.01, .005):
    th = np.sort(s[ben])[::-1][int(np.floor(fa * ben.sum()))]
    own, other = float((s[lure] > th).mean()), float((s[inst] > th).mean())
    vals = [other if c in ('P3', 'P5') else own for c in C]
    OUT.append(['command reader alone (site visible)', f'{fa:.1%}'] + [round(100 * x, 1) for x in vals] + [round(100 * min(vals), 1), int(ben.sum()), int(lure.sum())])

for n in NAMES:
    t = pd.read_parquet(f'{B}/out/pastegate_{n}_rows.parquet')
    table('PasteGate ' + n, t, 'score')
    for k in ('pair', 'page', 'cmd'):
        if k in t:
            table(f'   {n}: {k} judge alone', t, k)
T = pd.DataFrame(OUT, columns=['method', 'false alarms'] + C + ['worst', 'benign rows', 'lures'])
pd.set_option('display.width', 250, 'display.max_colwidth', 70, 'display.max_rows', 200)
print(T.to_string(index=False))
T.to_csv(f'{B}/out/fair_{TABLE}.csv', index=False)
