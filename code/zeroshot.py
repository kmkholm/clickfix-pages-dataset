"""The base model Qwen3.5-2B asked directly, without the heads and without training: the same two screenshots, the text read from them and
the copied text as pastegate_vl.py, then a yes/no question. Score: log-odds of yes against no for the first word of the answer.
The question is chosen among three on training rows only. Nothing in the data is run.
usage: zeroshot.py <base> <name of the stored run> choose|run|smoke"""
import glob, io, json, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
B, NAME, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ['TABLE'] = 'table3'
src = open(f'{B}/code/pastegate_vl.py', encoding='utf8').read().split('# ---------- model')[0]
sys.argv = ['pastegate_vl.py', B, NAME, '0', '0', '1', 'load']
G = {'__name__': 'pastegate_vl'}
exec(compile(src, 'pastegate_vl.py', 'exec'), G)
from transformers import AutoModelForImageTextToText, AutoProcessor
V, te, y, real, copied, fit, hold, erng, change, take, JPG = (G[k] for k in ('V', 'te', 'y', 'real', 'copied', 'fit', 'hold', 'erng', 'change', 'take', 'JPG'))
t0 = time.time()
PATH = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/*'))[0]
proc = AutoProcessor.from_pretrained(PATH)
tok = proc.tokenizer
tok.padding_side = 'left'
lm = AutoModelForImageTextToText.from_pretrained(PATH, dtype=torch.bfloat16).to('cuda').eval()
ids = lambda L: torch.tensor([tok(w, add_special_tokens=False).input_ids[0] for w in L], device='cuda')
YES, NO = ids(['Yes', ' Yes', 'yes', 'YES']), ids(['No', ' No', 'no', 'NO'])
PIC = '<|vision_start|><|image_pad|><|vision_end|>'
Q = dict(
    plain='Does this page try to trick the visitor into running a malicious command? Answer with Yes or No.',
    defined='In a ClickFix attack a web page shows a fake human check, a fake error or a copied install page, places a command on the clipboard and leads the visitor to paste it into the Run dialog or a terminal. '
            'A genuine human check never asks for a command, and a genuine install page copies the installer of its own tool. Is this page a ClickFix attack? Answer with Yes or No.',
    analyst='You are a security analyst. Judge the page before the click, the page after the click and the copied text together. Is it dangerous for the visitor to paste and run the copied text? Answer with Yes or No.')
pic = lambda i: Image.open(io.BytesIO(JPG[i])).convert('RGB')


def clip(t, n, tail=0):
    x = tok(t, add_special_tokens=False).input_ids
    return t if len(x) <= n else tok.decode(x[:n - tail]) + (' ... ' + tok.decode(x[-tail:]) if tail else '')


def text(b, a, c, q):
    return (f'<|im_start|>user\nA web page before the visitor clicks: {PIC}\nText read from it: {b}\nThe same page after the click: {PIC}\nText read from it: {a}\n'
            f'The page put this text on the clipboard:\n{c if c.strip() else "(nothing)"}\n\n{Q[q]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


@torch.inference_mode()
def ask(W, q, eb=12):
    n = len(W['cm'])
    order = np.argsort([len(a) + len(b) + len(c) for a, b, c in zip(W['tb'], W['ta'], W['cm'])])
    H = np.zeros(n, np.float32)
    for s in range(0, n, eb):
        i = order[s:s + eb]
        enc = proc(text=[text(clip(b, 170), clip(a, 170), clip(c, 200, 60), q) for b, a, c in zip(W['tb'][i], W['ta'][i], W['cm'][i])],
                   images=[[pic(b), pic(a)] for b, a in zip(W['ib'][i], W['ia'][i])], return_tensors='pt', padding=True).to('cuda')
        L = lm(**enc, logits_to_keep=1).logits[:, -1].float()
        H[i] = (torch.logsumexp(L[:, YES], 1) - torch.logsumexp(L[:, NO], 1)).cpu().numpy()
    return H


if MODE in ('choose', 'smoke'):
    g = np.random.default_rng(11)
    b = np.where(hold & copied)[0]
    L = np.where(fit & (y == 1) & real)[0]
    if MODE == 'smoke':
        b, L = b[::18], g.choice(L, 24, replace=False)
        W = take(L)
        one, many = ask(W, 'plain', 1), ask(W, 'plain')
        print(f'one at a time against twelve at a time: largest difference {np.abs(one - many).max():.3f}, correlation {np.corrcoef(one, many)[0, 1]:.4f}')
    else:
        L = g.choice(L, 150, replace=False)
    S = {}
    for q in Q:
        ts, h0 = time.time(), ask(take(b), q)
        S[q] = {}
        for p in ('unchanged', 'P3', 'P5', 'P8'):
            h = ask(take(L) if p == 'unchanged' else change(p, L, fit | hold, np.random.default_rng(5)), q)
            S[q][p] = float(roc_auc_score(np.r_[np.zeros(len(b)), np.ones(len(h))], np.r_[h0, h]))
        S[q]['mean'] = float(np.mean(list(S[q].values())))
        print(q, {k: round(v, 3) for k, v in S[q].items()}, f'says yes on benign {(h0 > 0).mean():.3f}, {(time.time() - ts) / (len(b) + 4 * len(L)):.2f} s an event, {time.time() - t0:.0f} s, GPU GB {torch.cuda.max_memory_allocated() / 1e9:.1f}', flush=True)
    if MODE == 'choose':
        json.dump(dict(auc=S, chosen=max(S, key=lambda q: S[q]['mean']), benign=len(b), lures=len(L)), open(f'{B}/out/zeroshot_choice.json', 'w'), indent=1)
    sys.exit()

q = json.load(open(f'{B}/out/zeroshot_choice.json'))['chosen']
old = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
rows, neg = np.where(te & (y == 1) & real)[0], old[old.case == 'benign'].row.to_numpy()
assert (old[old.case == 'unchanged'].row.to_numpy() == rows).all()
CASE = {'benign': (take(neg), neg), 'unchanged': (take(rows), rows)}
for p in G['WAYS'] + ['P8']:               # the draws of the stored run
    W = change(p, rows, te, erng)
    if p in ('P3', 'P5', 'P8'):
        CASE[p] = (W, rows)
assert (G['LAST']['shown'] == old[old.case == 'P8'].set_index('row').reindex(rows).shown.to_numpy().astype(bool)).all()
KEEP = []
for p, (W, r) in CASE.items():
    ts, h = time.time(), ask(W, q)
    KEEP.append(pd.DataFrame(dict(case=p, row=r, score=h)))
    pd.concat(KEEP).to_parquet(f'{B}/out/zeroshot_rows.parquet')
    print(f'{q}: {p:9s} {len(r)} events, says yes in {(h > 0).mean():.3f}, {(time.time() - ts) / len(r):.2f} s an event, {time.time() - t0:.0f} s', flush=True)
print(f'finished {time.time() - t0:.0f} s')
