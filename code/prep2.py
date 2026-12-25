"""Second table: the first table plus every copied text of the documentation pages (data/benign_pairs.jsonl). One row per page and copied text."""
import glob, json, os, re, sys
import pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B = sys.argv[1]
d = pd.read_parquet(B + '/out/table.parquet')
norm = lambda u: re.sub(r'^https?://(www\.)?', '', u).rstrip('/')
D = {}
for l in open(B + '/data/benign_pairs.jsonl', encoding='utf8'):
    x = json.loads(l)
    D[x['url']] = x
R, hosts = [], set()
for x in D.values():
    if not x.get('commands') or not x.get('before') or not x.get('after') or x.get('error'):
        continue
    if re.search(r'attention required|access to this page has been den|you have been blocked|just a moment', x.get('title') or '', re.I):
        continue
    h = norm(x['url']).split('/')[0]
    hosts.add(norm(x['url']))
    for c in x['commands']:
        if c.strip():
            R.append(dict(y=0, kind='install', host=h, date='', command=c, before=x['before'], after=x['after'], title=x.get('title') or ''))
n0 = len(d)
if 'url' in d.columns:
    d = d[~((d.y == 0) & d.url.map(lambda u: norm(u or '') in hosts))]
p = pd.DataFrame(R)
p['ok'] = [os.path.exists(f'{B}/data/shots_benign/{b}.webp') and os.path.exists(f'{B}/data/shots_benign/{a}.webp') for b, a in zip(p.before, p.after)]
# a page already in the first table with the same first command is kept once: the new row wins
key = set(zip(p.host, p.command.str.strip()))
d = d[~((d.y == 0) & (d.kind == 'install') & [(h, (c or '').strip()) in key for h, c in zip(d.host, d.command)])]
t = pd.concat([d, p], ignore_index=True)
t.to_parquet(B + '/out/table2.parquet')
root = lambda y: '/data/shots/' if y else '/data/shots_benign/'
L = sorted({(B + root(y) + s + '.webp').replace('/', '\\') for y, b, a, ok in zip(t.y, t.before, t.after, t.ok) if ok for s in (b, a)} | {l.strip() for l in open(B + '/out/images.txt', encoding='utf8') if l.strip()}, key=lambda q: q.rsplit('\\', 1)[1])
open(B + '/out/images.txt', 'w', encoding='utf8', newline='\r\n').write('\n'.join(L) + '\n')
read = {json.loads(l)['id'] for f in glob.glob(B + '/out/ocr/t.*.jsonl') for l in open(f, encoding='utf8', errors='replace') if l.endswith('}\n')}
M = [q for q in L if q.rsplit('\\', 1)[1][:-5] not in read]
open(B + '/out/images_ocr.txt', 'w', encoding='utf8', newline='\r\n').write(''.join(q + '\n' for q in M))
print('first table rows', n0, '| kept', len(d), '| new rows', len(p), 'from', p.host.nunique(), 'sites,', p.before.nunique(), 'pages | images still without text', len(M))
print(t.groupby('kind').agg(n=('y', 'size'), ok=('ok', 'sum'), hosts=('host', 'nunique'), commands=('command', lambda s: s[s != ''].nunique())))
