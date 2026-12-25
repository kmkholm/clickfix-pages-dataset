"""The rows of a table exactly as the measuring scripts number them: kind, host, date, command. usage: rows.py <base> <table>"""
import glob, hashlib, json, sys
import numpy as np, pandas as pd
B, TABLE = sys.argv[1], sys.argv[2]
T = set()
for f in glob.glob(B + '/out/ocr/t.*.jsonl'):
    for l in open(f, encoding='utf8', errors='replace'):
        if l.endswith('}\n'):
            T.add(json.loads(l)['id'])
import os
P = set(np.load(B + '/out/' + os.environ.get('EMBED', 'embed.npz'))['id'].tolist())     # EMBED=<file>: another feature file (the same rows first, new pictures after them)
d = pd.read_parquet(B + '/out/' + TABLE + '.parquet')
d = d[d.ok & d.before.isin(P) & d.after.isin(P) & d.before.isin(T) & d.after.isin(T)].reset_index(drop=True)
base = d.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:]))
d['test'] = np.where(d.y == 1, d.date >= '2026-07-01', base.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2) == 1)
seen = set(base[(d.y == 1) & ~d.test])
d = d[~((d.y == 1) & d.test & base.isin(seen))].reset_index(drop=True)
d[['y', 'kind', 'host', 'date', 'command', 'test', 'before', 'after']].to_parquet(f'{B}/out/rows_{TABLE}.parquet')
print(len(d), d.groupby(['test', 'kind']).size().to_dict())
