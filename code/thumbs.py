"""Small copies of the page pictures for the vision-language model: the common window (first 1351 x 768 pixels) at 448 x 256, kept as JPEG bytes in one file.
usage: thumbs.py <base> <table> <threads>"""
import concurrent.futures as cf, io, os, sys, time
import numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
B, TABLE, TH = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.time()
R = pd.read_parquet(f'{B}/out/rows_{TABLE}.parquet')
need = {}
for y, b, a in zip(R.y, R.before, R.after):
    for s in (b, a):
        need[s] = B + ('/data/shots/' if y else '/data/shots_benign/') + s + '.webp'
P = f'{B}/out/thumbs.npz'
old = dict(np.load(P, allow_pickle=True)) if os.path.exists(P) else None
have = dict(zip(old['id'].tolist(), old['jpg'].tolist())) if old else {}
todo = [(k, v) for k, v in need.items() if k not in have]
def load(a):
    try:
        im = Image.open(a[1])
        im.draft('RGB', (1351, 768))
        im = im.convert('RGB')
        w, h = im.size
        c = Image.new('RGB', (1351, 768), (255, 255, 255))
        c.paste(im.crop((0, 0, min(1351, w), min(768, h))), (0, 0))
        o = io.BytesIO()
        c.resize((448, 256), Image.LANCZOS).save(o, 'JPEG', quality=88)
        return a[0], o.getvalue()
    except Exception as e:
        return a[0], None
bad = 0
with cf.ThreadPoolExecutor(TH) as ex:
    for n, (k, j) in enumerate(ex.map(load, todo)):
        if j is None:
            bad += 1
        else:
            have[k] = j
        if n % 2000 == 0:
            print(n, 'of', len(todo), round(time.time() - t0), 's', flush=True)
ids = list(have)
jp = np.empty(len(ids), object)
jp[:] = [have[k] for k in ids]
np.savez(P, id=np.array(ids), jpg=jp)
print('pictures', len(ids), '| could not be read', bad, '| MB', round(sum(len(x) for x in jp) / 1e6), '|', round(time.time() - t0), 's')
