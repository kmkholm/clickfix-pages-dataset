"""Third table: the second table plus the copied texts of the extra benign install pages (data/benign_pairs2.jsonl, then data/benign_pairs3.jsonl).
The rows of the second table keep their order, so they keep their numbers; the new rows come after them. usage: prep3.py <base>"""
import glob, json, os, re, sys
import pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B = sys.argv[1]
d = pd.read_parquet(B + '/out/table2.parquet')
norm = lambda u: re.sub(r'^https?://(www\.)?', '', u).rstrip('/')
D = {}
for f in ('benign_pairs2.jsonl', 'benign_pairs3.jsonl'):        # the second file: project pages of a code host, pressed again with hidden copy buttons included; its rows come last
    if os.path.exists(B + '/data/' + f):
        for l in open(B + '/data/' + f, encoding='utf8'):
            if l.endswith('}\n'):
                x = json.loads(l)
                if x.get('commands') or x['url'] not in D:
                    D.pop(x['url'], None)
                    D[x['url']] = x
have = set(zip(d.host[d.y == 0], d.command[d.y == 0].fillna('').str.strip()))
R, st = [], dict(pages=len(D), error=0, no_button=0, no_text=0, blocked=0, used=0)
for x in D.values():
    if x.get('error'):
        st['error'] += 1
        continue
    if not x.get('before') or not x.get('after'):
        st['no_button'] += 1
        continue
    if not x.get('commands'):
        st['no_text'] += 1
        continue
    if re.search(r'attention required|access to this page has been den|you have been blocked|just a moment|page not found|\b404\b', x.get('title') or '', re.I):
        st['blocked'] += 1
        continue
    h, n = norm(x['url']).split('/')[0], 0
    for c in x['commands']:
        if c.strip() and (h, c.strip()) not in have:
            have.add((h, c.strip()))
            R.append(dict(y=0, kind='install', host=h, date='', command=c, before=x['before'], after=x['after'], title=x.get('title') or '', url=x['url']))
            n += 1
    st['used'] += n > 0
p = pd.DataFrame(R)
p['ok'] = [os.path.exists(f'{B}/data/shots_benign/{b}.webp') and os.path.exists(f'{B}/data/shots_benign/{a}.webp') for b, a in zip(p.before, p.after)]
t = pd.concat([d, p], ignore_index=True)
t.to_parquet(B + '/out/table3.parquet')
L = sorted({(B + '/data/shots_benign/' + s + '.webp').replace('/', '\\') for b, a, ok in zip(p.before, p.after, p.ok) if ok for s in (b, a)} | {l.strip() for l in open(B + '/out/images.txt', encoding='utf8') if l.strip()}, key=lambda q: q.rsplit('\\', 1)[1])
open(B + '/out/images.txt', 'w', encoding='utf8', newline='\r\n').write('\n'.join(L) + '\n')
read = {json.loads(l)['id'] for f in glob.glob(B + '/out/ocr/t.*.jsonl') for l in open(f, encoding='utf8', errors='replace') if l.endswith('}\n')}
M = [q for q in L if q.rsplit('\\', 1)[1][:-5] not in read]
open(B + '/out/images_ocr.txt', 'w', encoding='utf8', newline='\r\n').write(''.join(q + '\n' for q in M))
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
PS = re.compile(r'\birm\b|\biwr\b|invoke-|powershell|pwsh|\biex\b|downloadstring|msiexec|start-process', re.I)
print(st)
print('second table rows', len(d), '| new rows', len(p), 'from', p.host.nunique(), 'hosts,', p.before.nunique(), 'pages | download-and-run among the new rows', int(p.command.map(lambda c: bool(GET.search(c))).sum()),
      '| with a PowerShell or installer word', int(p.command.map(lambda c: bool(PS.search(c))).sum()), '| images still without text', len(M))
