"""One table of all pages (malicious and benign) and the list of images still to be read. Commands stay text."""
import glob, gzip, json, os, re, sys
import pandas as pd
sys.stdout.reconfigure(encoding='utf8')
B = sys.argv[1]
R = []
for f in sorted(glob.glob(B + '/data/days/*.gz')):
    for x in json.load(gzip.open(f, 'rt', encoding='utf8'))['rows']:
        R.append(dict(y=1, kind='clickfix', host=x['domain'], date=x['timestamp'][:10], command=x['clipboardContent'] or '', before=x['before'], after=x['after'], title=x.get('pageTitle') or ''))
for k in ('doc', 'site', 'check', 'dark'):
    p = f'{B}/data/benign_{k}.jsonl'
    if not os.path.exists(p):
        continue
    D = {}
    for l in open(p, encoding='utf8'):
        x = json.loads(l)
        D[x['url']] = x
    for x in D.values():
        if not x.get('before') or not x.get('after') or x.get('error'):
            continue
        refused = bool(re.search(r'attention required|access to this page has been den|you have been blocked', (x.get('title') or '') + ' ' + (x.get('text') or '')[:300], re.I))
        kind = 'blocked' if refused else 'check' if x.get('challenge') else 'install' if x.get('copied') else 'ordinary'
        R.append(dict(y=0, kind=kind, host=re.sub(r'^https?://(www\.)?', '', x['url']).split('/')[0], date='', command=x.get('command') or '', before=x['before'], after=x['after'], title=x.get('title') or ''))
d = pd.DataFrame(R)
root = lambda y: '/data/shots/' if y else '/data/shots_benign/'
d['ok'] = [bool(b) and bool(a) and os.path.exists(B + root(y) + b + '.webp') and os.path.exists(B + root(y) + a + '.webp') for y, b, a in zip(d.y, d.before, d.after)]
d.to_parquet(B + '/out/table.parquet')
L = sorted({(B + root(y) + s + '.webp').replace('/', '\\') for y, b, a, ok in zip(d.y, d.before, d.after, d.ok) if ok for s in (b, a)}, key=lambda p: p.rsplit('\\', 1)[1])
open(B + '/out/images.txt', 'w', encoding='utf8', newline='\r\n').write('\n'.join(L) + '\n')
read = {json.loads(l)['id'] for f in glob.glob(B + '/out/ocr/t.*.jsonl') for l in open(f, encoding='utf8', errors='replace') if l.endswith('}\n')}
M = [p for p in L if p.rsplit('\\', 1)[1][:-5] not in read]
open(B + '/out/images_ocr.txt', 'w', encoding='utf8', newline='\r\n').write(''.join(p + '\n' for p in M))
print('images still without text', len(M))
print(d.groupby('kind').agg(n=('y', 'size'), ok=('ok', 'sum'), hosts=('host', 'nunique'), commands=('command', lambda s: s[s != ''].nunique())))
print('images', len(L), '| identical before and after', round((d.before == d.after).groupby(d.kind).mean() * 100).to_dict())
