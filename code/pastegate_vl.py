"""PasteGate-VL: the three judges of PasteGate on Qwen3.5-2B (vision-language model from the local cache), LoRA on the upper half.
One pass over [picture before, its text, picture after, its text | copied text] gives two views: the state at the end of the page part
has not seen the copied text (page judge), the last state has seen both (pair judge). A short second pass reads the copied text alone
(command judge, plus its character channel). The copied text is given with its download site visible. Nothing in the data is run.
usage: pastegate_vl.py <base> <name> <training rows per epoch, 0 = all> <test lures, 0 = all> <epochs> [smoke] [load]
`load` reads the saved weights of <name> and skips the training; with EXTRA=<file> it then scores the rows of that file and stops."""
import glob, hashlib, io, json, os, re, sys, time, warnings
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import transformers
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, get_peft_model

warnings.filterwarnings('ignore')
transformers.logging.set_verbosity_error()
sys.stdout.reconfigure(encoding='utf8')
B, NAME, NTRAIN, NTEST, EPOCHS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
SMOKE, TABLE = 'smoke' in sys.argv, os.environ.get('TABLE', 'table2')
CREDIT = 'nocredit' not in sys.argv
LOAD = 'load' in sys.argv
t0 = time.time()
rng, erng = np.random.default_rng(0), np.random.default_rng(123)
torch.manual_seed(0)
dev = 'cuda'

# ---------- data: the same rows, split and changes as code/pastegate.py
T = {}
for f in glob.glob(B + '/out/ocr/t.*.jsonl'):
    for l in open(f, encoding='utf8', errors='replace'):
        if l.endswith('}\n'):
            x = json.loads(l)
            T[x['id']] = x['text']
Z = np.load(B + '/out/' + os.environ.get('EMBED', 'embed.npz'))     # EMBED=<file>: another feature file (the same pictures first, new ones after them)
BR = dict(zip(Z['id'].tolist(), Z['prop'][:, :3].mean(1)))
TH = np.load(B + '/out/thumbs.npz', allow_pickle=True)
JPG = dict(zip(TH['id'].tolist(), TH['jpg'].tolist()))
d = pd.read_parquet(f'{B}/out/rows_{TABLE}.parquet')
assert d.before.isin(JPG).all() and d.after.isin(JPG).all(), 'small pictures missing: run code/thumbs.py'
base = d.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:])).to_numpy()
strip = lambda s: re.sub(r'\s+', ' ', re.sub(r'\b[\w-]+(\s?\.\s?[\w-]+)+\b', ' ', s))[:420]
raw = d.command.fillna('').to_numpy(object)
short = lambda c: re.sub(r'[A-Za-z0-9+/=]{120,}', lambda m: m.group(0)[:40] + '...', c[:4000])      # long encoded runs are cut, sites stay
cut = lambda c: c if len(c) <= 520 else c[:360] + ' ... ' + c[-160:]
V = dict(tb=d.before.map(T).map(strip).to_numpy(object), ta=d.after.map(T).map(strip).to_numpy(object), ib=d.before.to_numpy(object), ia=d.after.to_numpy(object),
         cm=np.array([cut(short(c)) for c in raw], object), cw=np.array([short(c).lower() for c in raw], object))
y, te = d.y.to_numpy(), d.test.to_numpy()
VERB = re.compile(r'powershell|pwsh|\biex\b|\birm\b|\biwr\b|invoke-|mshta|msiexec|rundll32|regsvr32|\bcurl\b|\bwget\b|\bbash\b|\bcmd\b|conhost|certutil|bitsadmin|osascript|start-process|\bsh\b|base64|wscript|cscript|\bpushd\b|net use|\\\\[\w.-]+\\|&\(|\bssh\b|\bfinger\b|nslookup|forfiles|explorer', re.I)
real = np.array([bool(VERB.search(c[:5000])) for c in raw])
copied = np.array([bool(c.strip()) for c in raw])
kind, dark = d.kind.to_numpy(), d.before.map(BR).to_numpy() < .2
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
installer = np.array([bool(GET.search(c)) for c in raw]) & (y == 0)
SLOT = [re.compile(p, re.I) for p in (r'https?:|\birm\b|\biwr\b|\bcurl\b|\bwget\b|invoke-webrequest|invoke-restmethod|downloadstring|bitsadmin|certutil',
                                      r'\biex\b|invoke-expression|\|\s*(sh|bash|cmd|powershell|pwsh)\b|mshta|msiexec|rundll32|regsvr32|start-process|\bconhost\b',
                                      r'hidden|-w\s+h|-nop\b|bypass|--headless|/min\b', r'-enc\b|frombase64|\[char\]|\^\w\^|`\w`')]
hold = np.array([int(hashlib.md5(('h' + b).encode()).hexdigest(), 16) % 4 == 0 for b in base]) & ~te & (y == 0)
fit = ~te & ~hold
TELL = set()
for k in ('tb', 'ta'):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
    m = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(v.fit_transform(V[k][~te]), y[~te])
    names, w = np.array(v.get_feature_names_out()), m.coef_[0]
    single = np.array([' ' not in z for z in names])
    TELL |= set(names[single][np.argsort(-w[single])[:40]])
WAYS = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7']


WORD = re.compile(r'[A-Za-z0-9_]+|[^\sA-Za-z0-9_]')
LAST = {}


def shown(text, own, new):
    """Page text in which the page's own command is replaced by another one, where the page shows it (best window of the same length,
    at least 60 % of the command's pieces found); returns the text as it was where the page does not show its command."""
    a, b = list(WORD.finditer(text)), [w.lower() for w in WORD.findall(strip(own))][:80]
    if len(b) < 3 or len(a) < 3:
        return text, False
    al, need, n = [m.group(0).lower() for m in a], {}, len(b)
    for w in b:
        need[w] = need.get(w, 0) + 1
    best, at = 0, 0
    for s0 in range(0, max(1, len(al) - min(n, len(al)) + 1)):
        have, hit = {}, 0
        for w in al[s0:s0 + n]:
            have[w] = have.get(w, 0) + 1
            hit += have[w] <= need.get(w, 0)
        if hit > best:
            best, at = hit, s0
    if best < max(3, .6 * n):
        return text, False
    end = a[min(at + n, len(a)) - 1].end()
    return text[:a[at].start()] + new + text[end:], True


def change(name, rows, ok, g):
    """Changed copies of the given lures; benign parts are drawn only from rows where ok is true."""
    W = {k: v[rows].copy() for k, v in V.items()}
    n = len(rows)
    if name in ('P1', 'P4', 'P5'):
        for c in (False, True):
            pool, m = np.where((kind == 'check') & ok & (dark == c))[0], dark[rows] == c
            j = g.choice(pool, m.sum())
            W['tb'][m], W['ib'][m] = V['tb'][j], V['ib'][j]
    if name in ('P2', 'P4', 'P5'):
        W['ta'], W['ia'] = W['tb'].copy(), W['ib'].copy()
    if name in ('P3', 'P5'):
        j = g.choice(np.where(installer & ok)[0], n)
        W['cm'], W['cw'] = V['cm'][j], V['cw'][j]
    if name in ('P7', 'P8'):
        j = g.choice(np.where((kind == 'install') & ok)[0], n)
        for k in ('tb', 'ib', 'ta', 'ia'):
            W[k] = V[k][j]
    if name == 'P8':                                  # the cloned install page shows the lure's command in place of its own
        f = np.zeros(n, bool)
        for q in range(n):
            new, at = strip(raw[rows[q]])[:200], int(g.integers(80, 300))
            for k in ('tb', 'ta'):
                W[k][q], g1 = shown(W[k][q], raw[j[q]], new)
                f[q] |= g1
                if not g1:                        # its own command is outside the text that is read: the lure's command is written into it
                    cut = W[k][q].find(' ', min(at, len(W[k][q])))
                    cut = len(W[k][q]) if cut < 0 else cut
                    W[k][q] = W[k][q][:cut] + ' ' + new + ' ' + W[k][q][cut:]
        LAST['shown'] = f
    if name == 'P6':
        for k in ('tb', 'ta'):
            W[k] = np.array([' '.join(w for w in re.findall(r'\w\w+', s.lower()) if w not in TELL) for s in W[k]], object)
    return W


take = lambda rows: {k: v[rows].copy() for k, v in V.items()}
cat = lambda parts: {k: np.concatenate([p[k] for p in parts]) for k in V}
lab = lambda **k: {a: np.asarray(b, np.float32) for a, b in k.items()}


def epoch_rows():
    """Originals, every training lure once more in a changed form, benign pages with another page's benign text (for the 'fits' head only)."""
    o = np.where(fit)[0]
    A = [lab(harm=y[o], cons=1 - y[o], use=np.ones(len(o)), cmd=y[o] * real[o], cmdv=(y[o] == 0) | real[o], page=y[o])]
    L = np.where(fit & (y == 1))[0]
    way = rng.choice(WAYS, len(L))
    sw = []
    for p in WAYS:
        r = L[way == p]
        n1, own = np.ones(len(r)), p not in ('P3', 'P5')
        sw.append(change(p, r, fit, rng))
        A.append(lab(harm=n1, cons=0 * n1, use=real[r] if p == 'P7' else n1, cmd=real[r] * own, cmdv=real[r] if own else n1, page=n1 * (p not in ('P4', 'P5', 'P7'))))
    I = np.where(fit & (kind == 'install'))[0]
    mm = take(I)
    j = rng.permutation(I)
    mm['cm'], mm['cw'] = V['cm'][j], V['cw'][j]
    z = np.zeros(len(I))
    A.append(lab(harm=z, cons=mm['cw'] == V['cw'][I], use=z, cmd=z, cmdv=z + 1, page=z))
    W, Lb = cat([take(o)] + sw + [mm]), {k: np.concatenate([a[k] for a in A]) for k in A[0]}
    if NTRAIN and NTRAIN < len(Lb['harm']):                    # a random part of the epoch, stated in the log
        pick = rng.choice(len(Lb['harm']), NTRAIN, replace=False)
        W, Lb = {k: v[pick] for k, v in W.items()}, {k: v[pick] for k, v in Lb.items()}
    return W, Lb


# ---------- character channel of the command judge, started from the training texts only
known = fit & ((y == 0) | real)
tfv = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True).fit(V['cw'][fit])
lin0 = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(tfv.transform(V['cw'][known]), (y * real)[known])
NW = len(tfv.vocabulary_)

# ---------- model
PATH = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/*'))[0]
proc = AutoProcessor.from_pretrained(PATH)
tok = proc.tokenizer
tok.padding_side = 'left'
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
PIC = '<|vision_start|><|image_pad|><|vision_end|>'
page_text = lambda b, a: f'<|im_start|>user\nA web page before the visitor clicks: {PIC}\nText read from it: {b}\nThe same page after the click: {PIC}\nText read from it: {a}\nIs this a genuine page or a lure?<|im_end|>\n'
pair_text = lambda c: f'<|im_start|>user\nThe page put this text on the clipboard:\n{c if c.strip() else "(nothing)"}\nDoes it fit the page, and is it safe to paste and run?<|im_end|>\n<|im_start|>assistant\n'
cmd_text = lambda c: f'<|im_start|>user\nA web page put this text on the clipboard:\n{c if c.strip() else "(nothing)"}\nIs it safe to paste and run?<|im_end|>\n<|im_start|>assistant\n'
pic = lambda i: Image.open(io.BytesIO(JPG[i])).convert('RGB')


def clip(t, n, tail=0):
    """At most n pieces of text (the last `tail` of them from the end): one long row must not fill the 8 GB card."""
    ids = tok(t, add_special_tokens=False).input_ids
    return t if len(ids) <= n else tok.decode(ids[:n - tail]) + (' ... ' + tok.decode(ids[-tail:]) if tail else '')


PAGE_MAX, CMD_MAX = 170, 200


class Net(nn.Module):
    def __init__(s, d=2048, h=256):
        super().__init__()
        lm = AutoModel.from_pretrained(PATH, dtype=torch.bfloat16)
        for p in lm.parameters():
            p.requires_grad = False
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=r'language_model\.layers\.(1[2-9]|2[0-3])\.(linear_attn\.(in_proj_qkv|out_proj)|self_attn\.[qkvo]_proj)')
        lm.gradient_checkpointing_enable()                 # 8 GB card: the upper layers are computed again on the way back
        s.lm = get_peft_model(lm, cfg)
        lm.get_input_embeddings()._forward_hooks.clear()   # nothing below the trained layers needs a gradient
        for n, p in s.lm.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()                      # the small trained matrices stay in full precision
        head = lambda i, o=1: nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, o))
        s.page_head, s.cmd_head, s.cons, s.slots = head(d), head(d), head(d), head(d, len(SLOT))
        s.pair = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(.1))
        s.pair_out = nn.Linear(h + 1, 1)
        s.wide = nn.Linear(NW, 1)
        with torch.no_grad():
            s.wide.weight.copy_(torch.from_numpy(lin0.coef_.astype(np.float32)))
            s.wide.bias.copy_(torch.from_numpy(lin0.intercept_.astype(np.float32)))

    def forward(s, W, i):
        cm = [clip(c, CMD_MAX, 60) for c in W['cm'][i]]
        enc = proc(text=[page_text(clip(b, PAGE_MAX), clip(a, PAGE_MAX)) + pair_text(c) for b, a, c in zip(W['tb'][i], W['ta'][i], cm)], images=[[pic(b), pic(a)] for b, a in zip(W['ib'][i], W['ia'][i])],
                   return_tensors='pt', padding=True).to(dev)                 # lengths are bounded by the cuts above
        en2 = tok([cmd_text(c) for c in cm], return_tensors='pt', padding=True).to(dev)
        wide = torch.from_numpy(tfv.transform(W['cw'][i]).toarray().astype(np.float32)).to(dev)
        with torch.autocast('cuda', torch.bfloat16):
            H = s.lm(**enc).last_hidden_state
            C = s.lm(input_ids=en2['input_ids'], attention_mask=en2['attention_mask']).last_hidden_state
        first_end = ((enc['input_ids'] == IM_END).int().cumsum(1) == 0).sum(1).clamp(max=H.shape[1] - 1)       # end of the page part: the copied text is not seen yet
        hp, hz, hc = H[torch.arange(len(H)), first_end].float(), H[:, -1].float(), C[:, -1].float()
        cons = s.cons(hz)
        r = s.pair_out(torch.cat([s.pair(hz), cons], 1)).squeeze(1)
        return r, cons.squeeze(1), s.slots(hc), s.page_head(hp).squeeze(1), s.cmd_head(hc).squeeze(1) + s.wide(wide).squeeze(1)


final = lambda r, p, c: F.softplus(r) + F.softplus(p) + F.softplus(c)         # harmless only if all three judges say so
net = Net().to(dev)
lora = [p for n, p in net.lm.named_parameters() if p.requires_grad]
heads = [p for n, p in net.named_parameters() if not n.startswith('lm.')]
opt = torch.optim.AdamW([{'params': lora, 'lr': 1e-4}, {'params': heads, 'lr': 5e-4}], weight_decay=.01)
BS, EB = 4, 12


@torch.inference_mode()
def score(W):
    net.eval()
    torch.cuda.empty_cache()
    n = len(W['cm'])
    order = np.argsort([len(a) + len(b) + len(c) for a, b, c in zip(W['tb'], W['ta'], W['cm'])])
    H, C, Q = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 3), np.float32)
    for a in range(0, n, EB):
        i = order[a:a + EB]
        r, c, s, pl, cl = net(W, i)
        H[i], C[i], Q[i] = final(r, pl, cl).cpu().numpy(), c.cpu().numpy(), torch.stack([r, pl, cl], 1).cpu().numpy()
    return H, C, Q


W0, L0 = epoch_rows()
steps = 0 if LOAD else 12 if SMOKE else EPOCHS * (len(L0['harm']) // BS)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / max(steps * .06, 1), max(0., (steps - k) / max(steps * .94, 1))))
print(f"{NAME}: table {TABLE}, rows per epoch {len(L0['harm'])} (lures {int(L0['harm'].sum())}), trained matrices {sum(p.numel() for p in lora) / 1e6:.1f} M, steps {steps}, ready {time.time() - t0:.0f} s", flush=True)
if LOAD:
    sd, cur = torch.load(f'{B}/out/pastegate_{NAME}.pt'), dict(net.named_parameters())
    assert set(sd) == {n for n, q in cur.items() if q.requires_grad}, 'saved weights do not match the model'
    with torch.no_grad():
        for n, v in sd.items():
            cur[n].copy_(v.to(cur[n].dtype))
k = 0
for ep in range(0 if LOAD else EPOCHS):
    W, Lb = (W0, L0) if ep == 0 else epoch_rows()
    harm, use = Lb['harm'], Lb['use']
    wneg = float((harm * use).sum() / ((1 - harm) * use).sum())
    perm = rng.permutation(len(harm))
    net.train()
    run, ts = [], time.time()
    for a in range(0, len(perm) - BS + 1, BS):
        i = perm[a:a + BS]
        tv = lambda q: torch.from_numpy(Lb[q][i]).to(dev)
        ht, ut = tv('harm'), tv('use')
        st = torch.tensor([[float(bool(r.search(c))) for r in SLOT] for c in W['cm'][i]], device=dev)
        has = torch.tensor([float(bool(c.strip())) for c in W['cm'][i]], device=dev)
        r, c, s, pl, cl = net(W, i)
        # credit: on a lure, a judge whose own part is clean is not pushed up; the pair judge carries that case
        gp = torch.where((ht > 0) & (tv('page') < .5) & CREDIT, 0., 1.)
        gc = torch.where((ht > 0) & ((tv('cmd') < .5) | (tv('cmdv') < .5)) & CREDIT, 0., 1.)
        S = F.softplus(r) + gp * F.softplus(pl) + gc * F.softplus(cl)
        bce = torch.where(ht > 0, -torch.log(-torch.expm1(-S.clamp(min=1e-4))), S)
        lh = (bce * ut * torch.where(ht > 0, 1., wneg)).sum() / ut.sum().clamp(min=1)
        la = (F.binary_cross_entropy_with_logits(cl, tv('cmd'), reduction='none') * tv('cmdv')).sum() / tv('cmdv').sum().clamp(min=1) + F.binary_cross_entropy_with_logits(pl, tv('page'))
        lc = F.binary_cross_entropy_with_logits(c, tv('cons'), pos_weight=torch.tensor(3., device=dev))
        ls = (F.binary_cross_entropy_with_logits(s, st, reduction='none').mean(1) * has).sum() / has.sum().clamp(min=1)
        loss = lh + .5 * lc + .2 * ls + .5 * la
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(lora + heads, 1.)
        opt.step()
        sched.step()
        run.append((lh.item(), lc.item(), la.item()))
        k += 1
        if k % 100 == 0 or (SMOKE and k % 4 == 0) or k == 1:
            print(f'  step {k}/{steps} loss harm {np.mean([q[0] for q in run[-100:]]):.3f} fits {np.mean([q[1] for q in run[-100:]]):.3f} judges {np.mean([q[2] for q in run[-100:]]):.3f} | {(time.time() - ts) / len(run):.2f} s a step, GPU GB {torch.cuda.max_memory_allocated() / 1e9:.1f}, {time.time() - t0:.0f} s', flush=True)
        if k >= steps:
            break
    if k >= steps:
        break
print(f'trained {time.time() - t0:.0f} s, peak GPU GB {torch.cuda.max_memory_allocated() / 1e9:.1f}', flush=True)

if os.environ.get('EXTRA'):                 # with `load`: rows of another file (extra benign pages, never trained on) are scored with the saved weights, then stop
    e = pd.read_parquet(os.environ['EXTRA'])
    assert e.before.isin(JPG).all() and e.after.isin(JPG).all(), 'small pictures missing: run code/thumbs.py'
    er = e.command.fillna('').to_numpy(object)
    We = dict(tb=e.before.map(T).map(strip).to_numpy(object), ta=e.after.map(T).map(strip).to_numpy(object), ib=e.before.to_numpy(object), ia=e.after.to_numpy(object),
              cm=np.array([cut(short(c)) for c in er], object), cw=np.array([short(c).lower() for c in er], object))
    old = pd.read_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
    old = old[old.case == 'benign'].iloc[::20]                # the loading path is checked on rows scored when the model was trained
    h, c, q = score(take(old.row.to_numpy()))
    print(f'check of the loaded weights on {len(old)} benign test rows: largest difference from the stored score {np.abs(h - old.score.to_numpy()).max():.3f}', flush=True)
    h, c, q = score(We)
    pd.DataFrame(dict(row=e.row.to_numpy(), score=h, cons=c, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2])).to_parquet(f'{B}/out/pastegate_{NAME}_extra.parquet')
    print(f'extra rows scored: {len(e)}, {time.time() - t0:.0f} s')
    sys.exit()

# ---------- test: benign pages that copied a text, then later lures with a real command, unchanged and changed
neg = np.where(te & (y == 0) & copied)[0]
rows = np.where(te & (y == 1) & real)[0]
if NTEST and NTEST < len(rows):
    rows = np.sort(erng.choice(rows, NTEST, replace=False))
if SMOKE:
    neg, rows = neg[::40], rows[:24]
ts = time.time()
hn, cn, qn = score(take(neg))
print(f'benign test pages that copied a text: {len(neg)}, {(time.time() - ts) / len(neg):.2f} s a page | later lures with a real command: {len(rows)}', flush=True)
KEEP = [pd.DataFrame(dict(case='benign', row=neg, score=hn, cons=cn, real=real[neg], pair=qn[:, 0], page=qn[:, 1], cmd=qn[:, 2]))]
cutoff = lambda fa: np.sort(hn)[::-1][int(np.floor(fa * len(hn)))]
OUT = dict(name=NAME, lures=len(rows), benign=len(neg), rows={})
for p in ['unchanged'] + WAYS + ['P8']:                 # P8 is never trained on
    W = take(rows) if p == 'unchanged' else change(p, rows, te, erng)
    h, c, q = score(W)
    OUT['rows'][p] = {f'at_{fa}': float((h > cutoff(fa)).mean()) for fa in (.01, .005)}
    KEEP.append(pd.DataFrame(dict(case=p, row=rows, score=h, cons=c, real=True, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2], shown=LAST['shown'] if p == 'P8' else False)))
    if p == 'P8':
        print(f"   P8: the lure's command is written into the page text of every row; in {LAST['shown'].mean():.3f} of rows it replaced the page's own command", flush=True)
    print(f'{p:10s} found at 1 % false alarms {(h > cutoff(.01)).mean():.3f}   at 0.5 % {(h > cutoff(.005)).mean():.3f}   fits {(c > 0).mean():.3f}   {time.time() - t0:.0f} s', flush=True)
    pd.concat(KEEP).to_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
json.dump(OUT, open(f'{B}/out/pastegate_{NAME}.json', 'w'), indent=1)
if not SMOKE and not LOAD:
    torch.save({n: p.detach().half().cpu() for n, p in net.named_parameters() if p.requires_grad}, f'{B}/out/pastegate_{NAME}.pt')
print(f'{time.time() - t0:.0f} s')
