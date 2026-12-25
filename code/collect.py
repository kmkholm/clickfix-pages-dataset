"""Read ClickFix Hunter day by day (text and screenshots only). Resumes: a finished day is skipped. Images are kept as WebP, once per distinct file."""
import json, gzip, sys, os, time, io, base64, hashlib, datetime as dt, urllib.request, concurrent.futures as cf, shutil
from PIL import Image
B = sys.argv[1]; os.makedirs(B + '/data/days', exist_ok=True); os.makedirs(B + '/data/shots', exist_ok=True); t0 = time.time(); st = dict(days=0, rows=0, bytes=0, fail=[])
def get(d, p):
    u = f'https://clickfix.carsonww.com/api/date/{d}?page={p}&limit=50'
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'research-client'}), timeout=180).read(); st['bytes'] += len(b); return json.loads(b)['data']
        except Exception as e: err = str(e)[:100]; time.sleep(60 if getattr(e, 'code', 0) == 429 else 6 * (k + 1))
    raise RuntimeError(err)
def shot(b):
    if not b: return None
    raw = base64.b64decode(b); h = hashlib.sha1(raw).hexdigest(); p = f'{B}/data/shots/{h}.webp'
    if not os.path.exists(p):
        try: im = Image.open(io.BytesIO(raw)).convert('RGB')
        except Exception: return 'bad'
        size = im.size; im = im.crop((0, 0, min(im.width, 2400), min(im.height, 1600))); im.save(p + '.tmp', 'WEBP', quality=82, method=4); os.replace(p + '.tmp', p)
    return h
def day(d):
    out = f'{B}/data/days/{d}.json.gz'
    if os.path.exists(out): return
    if shutil.disk_usage(B).free < 3e9: raise SystemExit('disk nearly full')
    try:
        rows, p, n = [], 1, 1
        while p <= n:
            j = get(d, p); n = j.get('totalPages') or 1; p += 1
            for x in j.get('data') or []:
                s = x.pop('screenshots', None) or {}; x['before'], x['after'] = shot(s.get('before')), shot(s.get('after')); rows.append(x)
        total = j.get('total')
        with gzip.open(out + '.tmp', 'wt', encoding='utf8') as f: json.dump(dict(date=d, total=total, rows=rows), f)
        os.replace(out + '.tmp', out); st['days'] += 1; st['rows'] += len(rows)
        if st['days'] % 25 == 0: print(round(time.time() - t0), 's', d, st['days'], 'days', st['rows'], 'rows', round(st['bytes'] / 1e6), 'MB', flush=True)
    except Exception as e: st['fail'].append((d, str(e)[:80]))
D = [(dt.date(2026, 12, 24) - dt.timedelta(i)).isoformat() for i in range((dt.date(2026, 12, 24) - dt.date(2024, 9, 1)).days + 1)]
with cf.ThreadPoolExecutor(3) as e: list(e.map(day, D))
json.dump(st, open(B + '/out/collect.json', 'w'), indent=1); print('finished', st)
