"""Third table: found when no benign download-and-run installer of the test side may be flagged, and benign sites with an alarm at the 1 % limit."""
import re, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B = sys.argv[1]
R = pd.read_parquet(f'{B}/out/rows_table3.parquet')
raw = R.command.fillna('').to_numpy(object)
copied = np.array([bool(c.strip()) for c in raw])
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
PS = re.compile(r'\birm\b|\biwr\b|invoke-|powershell|pwsh|\biex\b|downloadstring', re.I)
inst = np.array([bool(GET.search(c)) for c in raw]); psi = inst & np.array([bool(PS.search(c)) for c in raw])
site = R.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
C = ['unchanged', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
SRC = [('linear join', 'evade_hardened_table3', 'score'), ('larger of page and command', 'rivals2_hardened_table3', 'larger of page and command'), ('trees', 'rivals2_hardened_table3', 'trees over the five scores'),
       ('PasteGate v5t3', 'pastegate_v5t3', 'score'), ('PasteGate-VL vl2', 'pastegate_vl2', 'score'), ('vl2 pair judge', 'pastegate_vl2', 'pair')]
for name, f, col in SRC:
    t = pd.read_parquet(f'{B}/out/{f}_rows.parquet')
    b = t[t.case == 'benign']; b = b[copied[b.row.to_numpy()]]
    r, s = b.row.to_numpy(), b[col].to_numpy()
    out = []
    for lab, th in (('1 %', np.sort(s)[::-1][int(np.floor(.01 * len(s)))]), ('0.5 %', np.sort(s)[::-1][int(np.floor(.005 * len(s)))]), ('no installer', max(np.sort(s)[::-1][int(np.floor(.01 * len(s)))], s[inst[r]].max()))):
        v = {c: 100 * float((t[(t.case == c) & t.real.astype(bool)][col].to_numpy() > th).mean()) for c in C}
        fl = s > th
        out.append(f"{lab}: worst {min(v.values()):5.1f} (P5 {v['P5']:.1f} P7 {v['P7']:.1f} P8 {v['P8']:.1f}) | benign rows flagged {int(fl.sum())}, sites {len(set(site[r][fl]))} of {len(set(site[r]))}, PowerShell installers {int(fl[psi[r]].sum())} of {int(psi[r].sum())}, installers {int(fl[inst[r]].sum())} of {int(inst[r].sum())}")
    print(f'{name}\n   ' + '\n   '.join(out))
