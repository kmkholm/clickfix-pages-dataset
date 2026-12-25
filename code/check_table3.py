"""Check of the third-table result before it is believed: the highest benign rows, benign installers flagged, and whether the benign
installer commands of the test side were already seen in training (same command host on another site)."""
import re, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B, NAMES = sys.argv[1], sys.argv[2].split(',')
R = pd.read_parquet(f'{B}/out/rows_table3.parquet')
raw = R.command.fillna('').to_numpy(object)
copied = np.array([bool(c.strip()) for c in raw])
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
PS = re.compile(r'\birm\b|\biwr\b|invoke-|powershell|pwsh|\biex\b|downloadstring', re.I)
inst = np.array([bool(GET.search(c)) for c in raw]); psi = inst & np.array([bool(PS.search(c)) for c in raw])
te, y = R.test.to_numpy(), R.y.to_numpy()
HOST = re.compile(r'(?:https?://)?((?:[\w-]+\.)+[a-z]{2,})(?=[/:\s\'"|)]|$)', re.I)
b2 = lambda h: '.'.join(h.lower().split('.')[-2:])
hosts = [set(b2(h) for h in HOST.findall(c[:3000])) for c in raw]
site = R.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
trb = (~te) & (y == 0)
seen_hosts = set().union(*[hosts[i] for i in np.where(trb)[0]]) | set(site[trb])
seen_cmd = set(re.sub(r'\s+', ' ', raw[i].strip().lower()) for i in np.where(trb)[0] if raw[i].strip())
bt = te & (y == 0) & copied
exact = np.array([re.sub(r'\s+', ' ', c.strip().lower()) in seen_cmd for c in raw])
hseen = np.array([bool(h) and h <= seen_hosts for h in hosts])
print(f'benign test rows that copied a text {int(bt.sum())}; installers {int((bt & inst).sum())}, PowerShell {int((bt & psi).sum())}')
print(f'  installers whose exact text is also in benign training rows: {int((bt & inst & exact).sum())}; whose command hosts were all seen in benign training (as page site or inside a command): {int((bt & inst & hseen).sum())}; with an unseen host: {int((bt & inst & ~hseen).sum())} (PowerShell {int((bt & psi & ~hseen).sum())})')
C = ['unchanged', 'P3', 'P5', 'P7', 'P8']
for n in NAMES:
    t = pd.read_parquet(f'{B}/out/pastegate_{n}_rows.parquet')
    b = t[t.case == 'benign']; b = b[copied[b.row.to_numpy()]]
    r = b.row.to_numpy()
    for col in ('score', 'pair', 'cmd'):
        s = b[col].to_numpy()
        for fa in (.01, .005):
            th = np.sort(s)[::-1][int(np.floor(fa * len(s)))]
            fl = s > th
            # stricter limit: no benign installer with an unseen command host above it (and never below the limit of all benign rows)
            un = inst[r] & ~hseen[r]
            th2 = max(th, s[un].max()) if un.any() else th
            f = lambda q: ' '.join(f"{c} {100 * float((t[(t.case == c) & t.real.astype(bool)][col].to_numpy() > q).mean()):.1f}" for c in C)
            print(f'{n:5s} {col:5s} {fa:.1%}: flagged {int(fl.sum())} rows | installers {int(fl[inst[r]].sum())} of {int(inst[r].sum())} | PowerShell {int(fl[psi[r]].sum())} of {int(psi[r].sum())} | unseen-host installers {int(fl[un].sum())} of {int(un.sum())} | found: {f(th)}')
            print(f'{"":17s} stricter limit (no unseen-host installer flagged): found: {f(th2)}')
    s = b.score.to_numpy(); o = np.argsort(-s)[:20]
    print(f'--- {n}: the 20 highest benign test rows (limit at 1 % lets {int(np.floor(.01 * len(s)))} be alarms)')
    for i in o:
        k = r[i]
        print(f'  {s[i]:7.2f} pair {b.pair.to_numpy()[i]:6.2f} page {b.page.to_numpy()[i]:6.2f} cmd {b.cmd.to_numpy()[i]:6.2f} | {R.kind[k]:8s} {R.host[k][:28]:28s} {"new" if k >= 11026 else "old"} {"seen-host" if hseen[k] else "unseen"} | {re.sub(chr(10), " ", raw[k])[:110]}')
    L = t[(t.case == 'P8') & t.real.astype(bool)].sort_values('score').head(8)
    print(f'--- {n}: lowest P8 lures')
    for _, x in L.iterrows():
        print(f'  {x.score:7.2f} pair {x.pair:6.2f} cmd {x.cmd:6.2f} | {re.sub(chr(10), " ", raw[int(x.row)])[:130]}')
