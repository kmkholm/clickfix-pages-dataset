"""The enlarged benign side. The extra benign install pages of the third table are scored by every method exactly as it was trained
on the second table (none of these pages was seen in training). The limit is then set on the old and the new benign test rows together.
found = share of later lures with a real command above the limit, per case. usage: extra.py <base> <PasteGate run names, comma separated>"""
import os, re, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B, NAMES = sys.argv[1], [n for n in sys.argv[2].split(',') if n]
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
R2, R3 = pd.read_parquet(f'{B}/out/rows_table2.parquet'), pd.read_parquet(f'{B}/out/rows_table3.parquet')
N2 = len(R2)
assert (R3.command.fillna('').to_numpy()[:N2] == R2.command.fillna('').to_numpy()).all() and (R3.before.to_numpy()[:N2] == R2.before.to_numpy()).all(), 'the rows of the second table changed their numbers'
raw = R3.command.fillna('').to_numpy(object)
copied = np.array([bool(c.strip()) for c in raw])
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
PS = re.compile(r'\birm\b|\biwr\b|invoke-|powershell|pwsh|\biex\b|downloadstring', re.I)
inst = np.array([bool(GET.search(c)) for c in raw])
psi = inst & np.array([bool(PS.search(c)) for c in raw])
te = R3.test.to_numpy()
new = np.arange(len(R3)) >= N2
site = R3.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
print(f'second table: benign test rows that copied a text {int((te & (R3.y == 0) & copied & ~new).sum())} from {len(set(site[te & (R3.y == 0) & copied & ~new]))} sites, download-and-run installers {int((te & inst & (R3.y == 0) & ~new).sum())}, of them PowerShell {int((te & psi & (R3.y == 0) & ~new).sum())}')
print(f'extra rows: {int(new.sum())} from {len(set(site[new]))} sites | test side {int((new & te).sum())} rows, {len(set(site[new & te]))} sites, installers {int((new & te & inst).sum())}, PowerShell {int((new & te & psi).sum())}'
      f' | training side {int((new & ~te).sum())} rows, {len(set(site[new & ~te]))} sites, installers {int((new & ~te & inst).sum())}, PowerShell {int((new & ~te & psi).sum())}')
sp = lambda x: np.logaddexp(0, x)
SRC = [('linear join, trained on changed lures', 'evade_hardened_table2', 'score'), ('larger of page and command', 'rivals2_hardened_table2', 'larger of page and command'), ('trees, trained on changed lures', 'rivals2_hardened_table2', 'trees over the five scores')]
for n in NAMES:
    SRC += [(f'PasteGate {n}', f'pastegate_{n}', 'score'), (f'   {n}: pair judge', f'pastegate_{n}', 'pair'), (f'   {n}: command judge', f'pastegate_{n}', 'cmd'), (f'   {n}: pair + page judges', f'pastegate_{n}', 'pp')]
OUT = []
for name, f, col in SRC:
    p1, p2 = f'{B}/out/{f}_rows.parquet', f'{B}/out/{f}_extra.parquet'
    if not (os.path.exists(p1) and os.path.exists(p2)):
        continue
    t, e = pd.read_parquet(p1), pd.read_parquet(p2)
    if col == 'pp':
        t['pp'], e['pp'] = sp(t.pair) + sp(t.page), sp(e.pair) + sp(e.page)
    b = t[t.case == 'benign']
    b = b[copied[b.row.to_numpy()]]
    et = e[te[e.row.to_numpy()]]
    for label, s, r in (('second table', b[col].to_numpy(), b.row.to_numpy()), ('with the extra pages', np.concatenate([b[col].to_numpy(), et[col].to_numpy()]), np.concatenate([b.row.to_numpy(), et.row.to_numpy()]))):
        for fa in (.01, .005):
            th = np.sort(s)[::-1][int(np.floor(fa * len(s)))]
            v = [100 * float((t[(t.case == c) & t.real.astype(bool)][col].to_numpy() > th).mean()) if (t.case == c).any() else np.nan for c in C]
            row = {'method': name, 'benign side': label, 'false alarms': f'{fa:.1%}', 'benign rows': len(s)}
            row.update({c: round(x, 1) for c, x in zip(C, v)})
            row['worst'] = round(float(np.nanmin(v)), 1)
            row['installers flagged'] = f'{int((s[inst[r]] > th).sum())} of {int(inst[r].sum())}'
            row['PowerShell installers flagged'] = f'{int((s[psi[r]] > th).sum())} of {int(psi[r].sum())}'
            OUT.append(row)
    # the extra rows of the training side were not seen in training either: how many lie above the old 1 % limit
    old = np.sort(b[col].to_numpy())[::-1][int(np.floor(.01 * len(b)))]
    en = e[~te[e.row.to_numpy()]]
    print(f'{name:42s} above the old 1 % limit: extra test-side rows {100 * float((et[col] > old).mean()):5.1f} % of {len(et)}, extra training-side rows {100 * float((en[col] > old).mean()) if len(en) else float("nan"):5.1f} % of {len(en)};'
          f' PowerShell installers among all extra rows {int((e[col].to_numpy() > old)[psi[e.row.to_numpy()]].sum())} of {int(psi[e.row.to_numpy()].sum())}')
T = pd.DataFrame(OUT)
pd.set_option('display.width', 330, 'display.max_colwidth', 50, 'display.max_rows', 300)
print()
print(T[['method', 'benign side', 'false alarms', 'benign rows', 'unchanged', 'P3', 'P5', 'P7', 'P8', 'worst', 'installers flagged', 'PowerShell installers flagged']].to_string(index=False))
T.to_csv(f'{B}/out/extra_table3.csv', index=False)
