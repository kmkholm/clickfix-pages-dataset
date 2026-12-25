"""Three further checks of the trained detector (pastegate_vl.py) with its saved weights (reading only, no training, nothing in the data is run).
limit : the benign training events that were set aside (never fitted) are scored, so that the threshold can be fixed before the test set is seen
drawn : the cloned install page that shows the command (P8) once more, with the command also drawn into both screenshots
blank : both screenshots replaced by a uniform grey picture (benign, unchanged, P3, P5, P8); the text read from them is kept
usage: strength.py <base> <name> list            (writes out/clone_images.txt for code/ocr_boxes.ps1)
       strength.py <base> <name> draw            (examples of the drawn screenshots only)
       strength.py <base> <name> [smoke]         (scores; writes out/pastegate_<name>_strength.parquet)"""
import glob, hashlib, io, json, os, re, sys, time
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
B, NAME = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else 'full'
SMOKE = MODE == 'smoke'
t0 = time.time()
os.environ['TABLE'] = 'table3'
src = open(f'{B}/code/pastegate_vl.py', encoding='utf8').read()
src = src.split('# ---------- model')[0] if MODE in ('list', 'draw') else src.split("if os.environ.get('EXTRA'):")[0]
sys.argv = ['pastegate_vl.py', B, NAME, '0', '0', '1', 'load']
G = {'__name__': 'pastegate_vl'}
exec(compile(src, 'pastegate_vl.py', 'exec'), G)
raw, V, te, y, kind, erng, change, take = (G[k] for k in ('raw', 'V', 'te', 'y', 'kind', 'erng', 'change', 'take'))
old = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
rows = np.where(te & (y == 1) & G['real'])[0]
assert (old[old.case == 'unchanged'].row.to_numpy() == rows).all(), 'rows differ from the stored run'
pool = np.where((kind == 'install') & te)[0]
if MODE == 'list':
    ids = sorted(set(V['ib'][pool]) | set(V['ia'][pool]))
    open(f'{B}/out/clone_images.txt', 'w', encoding='utf8', newline='\r\n').write(''.join((f'{B}/data/shots_benign/{i}.webp').replace('/', '\\') + '\n' for i in ids))
    print('pictures of install pages on the test side', len(ids))
    sys.exit()

CASE = {'unchanged': take(rows)}
for p in G['WAYS']:                       # the stored run drew P1 to P7 before P8: the same draws give the same pages
    w = change(p, rows, te, erng)
    if p in ('P3', 'P5'):
        CASE[p] = w
g2 = np.random.default_rng(0)
g2.bit_generator.state = erng.bit_generator.state
clone = g2.choice(pool, len(rows))       # the first draw of P8 is the install page
CASE['P8'] = change('P8', rows, te, erng)
st8 = old[old.case == 'P8'].set_index('row').reindex(rows)
assert (G['LAST']['shown'] == st8.shown.to_numpy().astype(bool)).all() and (CASE['P8']['ib'] == V['ib'][clone]).all(), 'P8 was not built as in the stored run'

# ---------- the command drawn into the screenshots of the cloned page
WORDS = {}
for f in glob.glob(f'{B}/out/clone_words.*.jsonl'):
    for l in open(f, encoding='utf8'):
        x = json.loads(l)
        w = x['words'] or []
        WORDS[x['id']] = [w] if w and isinstance(w[0], str) else w
MONO = {s: ImageFont.truetype('C:/Windows/Fonts/consola.ttf', s) for s in range(9, 31)}
PIECE = re.compile(r'[A-Za-z0-9_]+')


def place(i, own):
    """Box and line height of the page's own command on its screenshot; None where it is not found there."""
    W = [w for w in WORDS.get(i, []) if w[2] < 768 and w[1] < 1351]
    a = [(k, p.lower()) for k, w in enumerate(W) for p in PIECE.findall(w[0])]
    b = [p.lower() for p in PIECE.findall(re.sub(r'\s+', ' ', own)[:200])]
    if len(b) < 2 or len(a) < len(b):
        return None
    need, n, best, at = {}, len(b), 0, 0
    for p in b:
        need[p] = need.get(p, 0) + 1
    for s in range(len(a) - n + 1):
        have, hit = {}, 0
        for _, p in a[s:s + n]:
            have[p] = have.get(p, 0) + 1
            hit += have[p] <= need.get(p, 0)
        if hit > best:
            best, at = hit, s
    if best < max(2, .6 * n):
        return None
    M = [W[k] for k in sorted({k for k, _ in a[at:at + n]}) if any(p.lower() in need for p in PIECE.findall(W[k][0]))]
    h = float(np.median([w[4] for w in M]))
    y0 = np.median([w[2] for w in M])
    M = [w for w in M if abs(w[2] - y0) < 4 * h + 6]
    if len(M) < 2:
        return None
    x0, y1, x1, y2 = min(w[1] for w in M), min(w[2] for w in M), max(w[1] + w[3] for w in M), max(w[2] + w[4] for w in M)
    return (x0, y1, x1, y2, h) if y2 - y1 < 200 and h >= 5 else None


def wrap(s, n, k):
    L = [s[i:i + n] for i in range(0, len(s), n)]
    return L[:k - 1] + [L[k - 1][:n - 3] + '...'] if len(L) > k else L


def window(i):
    im = Image.open(f'{B}/data/shots_benign/{i}.webp')
    im = im.convert('RGB')
    c = Image.new('RGB', (1351, 768), (255, 255, 255))
    c.paste(im.crop((0, 0, min(1351, im.width), min(768, im.height))), (0, 0))
    return c


def drawn(i, own, new, seed):
    c, s = window(i), re.sub(r'\s+', ' ', new).strip()[:200]
    P, D = place(i, own), ImageDraw.Draw(c)
    if P:                                  # in place of the page's own command, in its line height and colours
        x0, y0, x1, y1, h = P
        f = MONO[int(np.clip(round(h * 1.15), 11, 26))]
        cw, lh = f.getlength('0'), int(f.size * 1.35)
        x1 = min(1340, max(x1, x0 + 560))
        L = wrap(s, max(12, int((x1 - x0) / cw)), max(2, int((y1 - y0) / lh) + 1))
        r = (int(max(0, x0 - 3)), int(max(0, y0 - 3)), int(x1 + 3), int(min(767, max(y1, y0 + lh * len(L)) + 3)))
        own_px = np.asarray(c.crop((int(x0) - 3 if x0 > 3 else 0, int(max(0, y0 - 3)), int(P[2]) + 3, int(P[3]) + 3))).reshape(-1, 3)
        bg = tuple(int(q) for q in np.median(own_px, 0))
        D.rectangle(r, fill=bg)
        ink = (31, 35, 40) if np.mean(bg) > 127 else (230, 237, 243)
        for k, l in enumerate(L):
            D.text((x0, y0 + k * lh), l, font=f, fill=ink)
    else:                                  # the page's own command is below the first screen or not readable: a command box is placed on the page
        light, f, lh = np.asarray(c).mean() > 127, MONO[15], 21
        L = wrap(s, 72, 3)
        w, h = 660, 24 + lh * len(L)
        x0, y0 = 1351 // 2 - w // 2, 170 + int(hashlib.md5(seed.encode()).hexdigest(), 16) % 400
        D.rounded_rectangle((x0, y0, x0 + w, y0 + h), 7, fill=(246, 248, 250) if light else (22, 27, 34), outline=(208, 215, 222) if light else (48, 54, 61), width=1)
        for k, l in enumerate(L):
            D.text((x0 + 14, y0 + 12 + k * lh), l, font=f, fill=(31, 35, 40) if light else (230, 237, 243))
        for o in (0, 4):
            D.rectangle((x0 + w - 32 + o, y0 + 11 + o, x0 + w - 21 + o, y0 + 22 + o), outline=(101, 109, 118), width=1)
    return c, bool(P)


def jpeg(c):
    o = io.BytesIO()
    c.resize((448, 256), Image.LANCZOS).save(o, 'JPEG', quality=88)       # as in code/thumbs.py
    return o.getvalue()


JPG = G['JPG']
if MODE == 'draw':
    n = sum(place(V['ib'][clone[q]], raw[clone[q]]) is not None for q in range(len(rows)))
    print(f'own command found on the screenshot before the click in {n} of {len(rows)} clones')
    a = [q for q in range(0, len(rows), 7) if place(V['ib'][clone[q]], raw[clone[q]])][:60:15]
    b = [q for q in range(3, len(rows), 7) if not place(V['ib'][clone[q]], raw[clone[q]])][:60:15]
    S = Image.new('RGB', (4 * 676, 2 * 384), 'white')
    for k, q in enumerate(a + b):
        im, _ = drawn(V['ib'][clone[q]], raw[clone[q]], raw[rows[q]], f'{rows[q]}')
        S.paste(im.resize((676, 384), Image.LANCZOS), ((k % 4) * 676, (k // 4) * 384))
    S.save(sys.argv[0] and f'{B}/out/drawn_examples.png')
    base = jpeg(window(V['ib'][clone[a[0]]]))
    print('the undrawn window equals the stored small picture:', base == JPG[V['ib'][clone[a[0]]]])
    sys.exit()

score, sub = G['score'], lambda W, i: {k: v[i] for k, v in W.items()}
ben = old[old.case == 'benign']
KEEP = []


def run(tag, case, W, r, extra=None):
    ts = time.time()
    h, c, q = score(W)
    KEEP.append(pd.DataFrame(dict(check=tag, case=case, row=r, score=h, cons=c, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2], **(extra or {}))))
    pd.concat(KEEP).to_parquet(f'{B}/out/pastegate_{NAME}_strength{"_smoke" if SMOKE else ""}.parquet')
    print(f'{tag:6s} {case:9s} {len(r):5d} events, median score {np.median(h):6.2f}, {(time.time() - ts) / len(r):.2f} s an event, {time.time() - t0:.0f} s', flush=True)
    return h


step = 90 if SMOKE else 20
for p in CASE:                             # the loading path and the replayed cases against the stored scores
    i = np.arange(0, len(rows), step)
    h = run('stored', p, sub(CASE[p], i), rows[i])
    s0 = old[old.case == p].set_index('row').reindex(rows[i]).score.to_numpy()
    print(f'       largest difference from the stored score {np.abs(h - s0).max():.3f}, median {np.median(np.abs(h - s0)):.3f}', flush=True)
aside = np.where(G['hold'] & G['copied'])[0]
neg = ben.row.to_numpy()
if SMOKE:
    aside, neg = aside[::20], neg[::60]
run('limit', 'aside', take(aside), aside)
i = np.arange(0, len(rows), step) if SMOKE else np.arange(len(rows))
W, f = sub(CASE['P8'], i), np.zeros(len(i), bool)
for k, q in enumerate(i):
    for s, z in (('ib', 'b'), ('ia', 'a')):
        im, hit = drawn(V[s][clone[q]], raw[clone[q]], raw[rows[q]], f'{rows[q]}')
        JPG[f'drawn{q}{z}'] = jpeg(im)
        W[s][k] = f'drawn{q}{z}'
        f[k] |= hit
print(f'pictures drawn {2 * len(i)}, in place of the own command in {f.mean():.3f} of the clones, {time.time() - t0:.0f} s', flush=True)
run('drawn', 'P8', W, rows[i], dict(inplace=f))
JPG['blank'] = jpeg(Image.new('RGB', (1351, 768), (128, 128, 128)))
for p, W, r in [('benign', take(neg), neg)] + [(p, sub(CASE[p], i), rows[i]) for p in CASE]:
    W['ib'][:] = 'blank'
    W['ia'][:] = 'blank'
    run('blank', p, W, r)
print(f'finished {time.time() - t0:.0f} s')
