"""PasteGate, first version. The question it answers: does the copied command fit what the page is?
Encoder: ModernBERT-base (already on this computer), trained further. Page = text read off both pictures + frozen picture features;
command = masked text. These are the same inputs the simple rivals had.
New parts: (1) consistency module: cross-attention between command and page; (2) training with exchanged parts;
(3) action heads on the command, for the explanation. Nothing in the data is run.
usage: pastegate.py <base> <name> <epochs> [nocross] [smoke]"""
import glob, hashlib, json, os, re, sys, time, warnings
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import transformers
from transformers import AutoModel, AutoTokenizer

transformers.logging.set_verbosity_error()
try:
    transformers.utils.logging.disable_progress_bar()
except Exception:
    pass

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf8')
B, NAME, EPOCHS = sys.argv[1], sys.argv[2], int(sys.argv[3])
CROSS, SMOKE, LOAD, NOSWAP, OR3 = 'nocross' not in sys.argv, 'smoke' in sys.argv, 'load' in sys.argv, 'noswap' in sys.argv, 'noor' not in sys.argv
WIDE = 'nowide' not in sys.argv
CREDIT = 'nocredit' not in sys.argv
SITE = 'site' in sys.argv            # the match module reads the command with its download site visible; the command judge keeps the masked text
TABLE = os.environ.get('TABLE', 'table')
t0 = time.time()
SEED = int(os.environ.get('SEED', 0))          # training order, exchanged copies and new weights; the test changes keep their own fixed seed
rng, erng = np.random.default_rng(SEED), np.random.default_rng(123)
torch.manual_seed(SEED)

# ---------- data: the same table, split and masking as the simple rivals (code/evade.py)
T = {}
for f in glob.glob(B + '/out/ocr/t.*.jsonl'):
    for l in open(f, encoding='utf8', errors='replace'):
        if l.endswith('}\n'):
            x = json.loads(l)
            T[x['id']] = x['text']
Z = np.load(B + '/out/' + os.environ.get('EMBED', 'embed.npz'))     # EMBED=<file>: another feature file (the same pictures first, new ones after them)
P = {i: k for k, i in enumerate(Z['id'].tolist())}
R50, BRIGHT = Z['r50'].astype(np.float32), Z['prop'][:, :3].mean(1)
d = pd.read_parquet(B + '/out/' + TABLE + '.parquet')
d = d[d.ok & d.before.isin(P) & d.after.isin(P) & d.before.isin(T) & d.after.isin(T)].reset_index(drop=True)
base = d.host.map(lambda h: '.'.join(h.split(':')[0].split('.')[-2:]))
d['test'] = np.where(d.y == 1, d.date >= '2026-07-01', base.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2) == 1)
seen = set(base[(d.y == 1) & ~d.test])
keep = ~((d.y == 1) & d.test & base.isin(seen))
d, base = d[keep].reset_index(drop=True), base[keep].to_numpy()
strip = lambda s: re.sub(r'\b[\w-]+(\s?\.\s?[\w-]+)+\b', ' ', s)


def mask(s):
    s = re.sub(r'[A-Za-z0-9+/=]{200,}', ' LONG ', s[:5000])
    return re.sub(r'[A-Za-z0-9+/=]{40,}', ' LONG ', re.sub(r'\d+', '0', re.sub(r'(?:https?://)?[\w-]+(\.[\w-]+)+', ' HOST ', s)))


seen = lambda s: re.sub(r'[A-Za-z0-9+/=]{40,}', ' LONG ', s[:5000])      # site and path stay, long encoded runs are cut
V = dict(tb=d.before.map(T).map(strip).to_numpy(object), ta=d.after.map(T).map(strip).to_numpy(object), xb=d.before.map(P).to_numpy(), xa=d.after.map(P).to_numpy(), cm=d.command.fillna('').map(mask).to_numpy(object),
         cs=d.command.fillna('').map(seen).to_numpy(object))
y, te = d.y.to_numpy(), d.test.to_numpy()
VERB = re.compile(r'powershell|pwsh|\biex\b|\birm\b|\biwr\b|invoke-|mshta|msiexec|rundll32|regsvr32|\bcurl\b|\bwget\b|\bbash\b|\bcmd\b|conhost|certutil|bitsadmin|osascript|start-process|\bsh\b|base64|wscript|cscript|\bpushd\b|net use|\\\\[\w.-]+\\|&\(|\bssh\b|\bfinger\b|nslookup|forfiles|explorer', re.I)
RAWC = d.command.fillna('').to_numpy(object)
real = np.array([bool(VERB.search(c[:5000])) for c in d.command.fillna('')])       # the copied text is a command, not a number or an address
kind, dark = d.kind.to_numpy(), BRIGHT[V['xb']] < .2
GET = re.compile(r'\b(curl|wget|irm|iwr|invoke-\w+)\b.*(\||\biex\b|\bsh\b|\bbash\b|invoke-expression)', re.I | re.S)
installer = np.array([bool(GET.search(c)) for c in d.command.fillna('')]) & (y == 0)
HUM = re.compile(r"not a robot|you are (a )?human|you.re (a )?human|verif|captcha|security of your connection|checking (if|your)|unusual (web )?traffic|security check", re.I)
SLOT = [re.compile(p, re.I) for p in (r'https?:|\bHOST\b|\birm\b|\biwr\b|\bcurl\b|\bwget\b|invoke-webrequest|invoke-restmethod|downloadstring|bitsadmin|certutil',
                                      r'\biex\b|invoke-expression|\|\s*(sh|bash|cmd|powershell|pwsh)\b|mshta|msiexec|rundll32|regsvr32|start-process|\bconhost\b',
                                      r'hidden|-w\s+h|-nop\b|bypass|--headless|/min\b', r'-enc\b|frombase64|LONG|\[char\]|\^\w\^|`\w`')]
SLOTS = ('fetches from the network', 'runs what it fetched', 'hides or bypasses', 'encoded or obfuscated')
# a quarter of the benign training sites is never trained on: it sets the limit
hold = np.array([int(hashlib.md5(('h' + b).encode()).hexdigest(), 16) % 4 == 0 for b in base]) & ~te & (y == 0)
fit = ~te & ~hold
TELL = set()
for k in ('tb', 'ta'):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
    m = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(v.fit_transform(V[k][~te]), y[~te])
    names, w = np.array(v.get_feature_names_out()), m.coef_[0]
    single = np.array([' ' not in z for z in names])
    TELL |= set(names[single][np.argsort(-w[single])[:40]])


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
            W['tb'][m], W['xb'][m] = V['tb'][j], V['xb'][j]
    if name in ('P2', 'P4', 'P5'):
        W['ta'], W['xa'] = W['tb'].copy(), W['xb'].copy()
    if name in ('P3', 'P5'):
        j = g.choice(np.where(installer & ok)[0], n)
        W['cm'], W['cs'] = V['cm'][j], V['cs'][j]
    if name in ('P7', 'P8'):
        j = g.choice(np.where((kind == 'install') & ok)[0], n)
        for k in ('tb', 'xb', 'ta', 'xa'):
            W[k] = V[k][j]
    if name == 'P8':                                  # the cloned install page shows the lure's command in place of its own
        f = np.zeros(n, bool)
        for q in range(n):
            new, at = strip(RAWC[rows[q]])[:200], int(g.integers(80, 300))
            for k in ('tb', 'ta'):
                W[k][q], g1 = shown(W[k][q], RAWC[j[q]], new)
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


WAYS = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7']
# character channel of the command judge: 2- to 5-letter pieces of the command, with a linear start from the training commands only
known = fit & ((y == 0) | real)
tfv = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True).fit(V['cm'][fit])
lin0 = LogisticRegression(C=10, max_iter=300, class_weight='balanced').fit(tfv.transform(V['cm'][known]), (y * real)[known])
NW = len(tfv.vocabulary_)
take = lambda rows: {k: v[rows].copy() for k, v in V.items()}
cat = lambda parts: {k: np.concatenate([p[k] for p in parts]) for k in V}


def epoch_rows():
    """Originals, every training lure once more in a changed form, and benign pages with another page's benign command (for the consistency head only).
    Labels per row: harm, fits, is harm trained, is the command harmful by itself (and is that known), does the page look like a lure."""
    o = np.where(fit)[0]
    lab = lambda **k: {a: np.asarray(b, np.float32) for a, b in k.items()}
    A = [lab(harm=y[o], cons=1 - y[o], use=np.ones(len(o)), cmd=y[o] * real[o], cmdv=(y[o] == 0) | real[o], page=y[o])]
    if NOSWAP:                                   # ablation: no exchanged parts in training
        return take(o), A[0]
    L = np.where(fit & (y == 1))[0]
    way = rng.choice(WAYS, len(L))
    sw = []
    for p in WAYS:
        r = L[way == p]
        n1, own = np.ones(len(r)), p not in ('P3', 'P5')         # in P3 and P5 the command is an ordinary install command
        sw.append(change(p, r, fit, rng))                         # an install page with a number or an address cannot be decided: not trained
        A.append(lab(harm=n1, cons=0 * n1, use=real[r] if p == 'P7' else n1, cmd=real[r] * own, cmdv=real[r] if own else n1, page=n1 * (p not in ('P4', 'P5', 'P7'))))
    I = np.where(fit & (kind == 'install'))[0]
    I = np.repeat(I, 3 if len(I) < 400 else 1)
    mm = take(I)
    j = rng.permutation(I)
    mm['cm'], mm['cs'] = V['cm'][j], V['cs'][j]
    z = np.zeros(len(I))
    A.append(lab(harm=z, cons=mm['cm'] == V['cm'][I], use=z, cmd=z, cmdv=z + 1, page=z))     # this group does not train the harm decision
    return cat([take(o)] + sw + [mm]), {k: np.concatenate([a[k] for a in A]) for k in A[0]}


# ---------- model
PATH = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--answerdotai--ModernBERT-base/snapshots/*'))[0]
tok = AutoTokenizer.from_pretrained(PATH)
MU, SD = R50[np.unique(np.concatenate([V['xb'][fit], V['xa'][fit]]))].mean(0), R50[np.unique(np.concatenate([V['xb'][fit], V['xa'][fit]]))].std(0) + 1e-6
dev = 'cuda'


def batch(W, i):
    pg = tok([s[:600] for s in W['tb'][i]], [s[:600] for s in W['ta'][i]], truncation='longest_first', max_length=320, padding=True, return_tensors='pt')
    cm = tok([(c if len(c) <= 700 else c[:450] + ' ... ' + c[-250:]) if c.strip() else 'no command' for c in W['cm'][i]], truncation=True, max_length=192, padding=True, return_tensors='pt')
    pic = torch.from_numpy(np.stack([(R50[W['xb'][i]] - MU) / SD, (R50[W['xa'][i]] - MU) / SD], 1))
    wide = torch.from_numpy(tfv.transform(W['cm'][i]).toarray().astype(np.float32))
    cs = tok([(c if len(c) <= 700 else c[:450] + ' ... ' + c[-250:]) if c.strip() else 'no command' for c in W['cs'][i]], truncation=True, max_length=192, padding=True, return_tensors='pt') if SITE else None
    return {k: v.to(dev) for k, v in pg.items()}, {k: v.to(dev) for k, v in cm.items()}, pic.to(dev), wide.to(dev), {k: v.to(dev) for k, v in cs.items()} if SITE else None


FROZEN = 12        # of 22 layers


class PasteGate(nn.Module):
    def __init__(s, cross=True, d=768, h=256):
        super().__init__()
        s.enc = AutoModel.from_pretrained(PATH)
        for p in list(s.enc.embeddings.parameters()) + [p for l in s.enc.layers[:FROZEN] for p in l.parameters()]:
            p.requires_grad = False                       # the lower layers stay as they are: the 8 GB card holds the rest
        s.cross = cross
        s.pic = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d))
        s.ask_page = nn.MultiheadAttention(d, 8, dropout=.1, batch_first=True)      # every command token looks for itself on the page
        s.ask_cmd = nn.MultiheadAttention(d, 8, dropout=.1, batch_first=True)       # every page token looks for itself in the command
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.cons = nn.Sequential(nn.Linear(4 * d, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, 1))
        s.harm = nn.Sequential(nn.Linear(4 * d + 1, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, 1))
        s.slots = nn.Linear(d, len(SLOT))
        s.page_head = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, 1))     # the page alone: does it look like a lure?
        s.cmd_head = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, 1))      # the command alone: harmful by itself?
        s.wide = nn.Linear(NW, 1)                                                                       # its character channel
        with torch.no_grad():
            s.wide.weight.copy_(torch.from_numpy(lin0.coef_.astype(np.float32)))
            s.wide.bias.copy_(torch.from_numpy(lin0.intercept_.astype(np.float32)))

    def forward(s, pg, cm, pic, wide, cs=None):
        Pg, C = s.enc(**pg).last_hidden_state.float(), s.enc(**cm).last_hidden_state.float()
        pm, cmk = pg['attention_mask'].bool(), cm['attention_mask'].bool()
        M = torch.cat([s.pic(pic), Pg], 1)
        mm = torch.cat([torch.ones(len(pic), 2, dtype=torch.bool, device=pic.device), pm], 1)
        mean = lambda X, k: (X * k.unsqueeze(-1)).sum(1) / k.sum(1, keepdim=True).clamp(min=1)
        c0, p0 = mean(C, cmk), mean(M, mm)
        Cs, csk = (s.enc(**cs).last_hidden_state.float(), cs['attention_mask'].bool()) if cs is not None else (C, cmk)      # what the match module reads
        cs0 = mean(Cs, csk)
        if s.cross:
            c1 = mean(s.n1(Cs + s.ask_page(Cs, M, M, key_padding_mask=~mm, need_weights=False)[0]), csk)
            p1 = mean(s.n2(M + s.ask_cmd(M, Cs, Cs, key_padding_mask=~csk, need_weights=False)[0]), mm)
        else:
            c1, p1 = cs0, p0
        z = torch.cat([cs0, p0, c1, p1], 1)
        cons = s.cons(z)
        return s.harm(torch.cat([z, cons], 1)).squeeze(1), cons.squeeze(1), s.slots(c0), s.page_head(p0).squeeze(1), s.cmd_head(c0).squeeze(1) + (s.wide(wide).squeeze(1) if WIDE else 0.)


def final(r, p, c):
    """Three judges: the pair, the page, the command. Harmless only if all three say so (noisy-or, as a sum of softplus)."""
    return F.softplus(r) + F.softplus(p) + F.softplus(c) if OR3 else r


net = PasteGate(CROSS).to(dev)
new = [p for n, p in net.named_parameters() if not n.startswith('enc.')]
opt = torch.optim.AdamW([{'params': [p for p in net.enc.parameters() if p.requires_grad], 'lr': 3e-5}, {'params': new, 'lr': 5e-4}], weight_decay=.01)
scaler = torch.amp.GradScaler('cuda')
BS = 16


@torch.inference_mode()
def score(W):
    net.eval()
    out, n = [], len(W['cm'])
    order = np.argsort([len(a) + len(b) for a, b in zip(W['tb'], W['ta'])])     # similar lengths together: faster
    for a in range(0, n, 96):
        i = order[a:a + 96]
        with torch.autocast('cuda', torch.float16):
            r, c, s, pl, cl = net(*batch(W, i))
        r, pl, cl = r.float(), pl.float(), cl.float()
        out.append((i, final(r, pl, cl).cpu().numpy(), c.float().cpu().numpy(), torch.stack([r, pl, cl], 1).cpu().numpy()))
    H, C, Q = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 3), np.float32)
    for i, h, c, q in out:
        H[i], C[i], Q[i] = h, c, q
    return H, C, Q


W0, L0 = epoch_rows()
h0 = L0['harm']
steps = 0 if LOAD else EPOCHS * (len(h0) // BS) if not SMOKE else 12
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / max(steps * .06, 1), max(0., (steps - k) / max(steps * .94, 1))))
if LOAD:
    print(net.load_state_dict({k: v.float() for k, v in torch.load(f'{B}/out/pastegate_{NAME}.pt').items()}, strict=False).unexpected_keys)
print(f"{NAME}: table {TABLE}, cross={CROSS}, exchanged parts in training={not NOSWAP}, three judges={OR3}, character channel={WIDE}, credit={CREDIT}, site visible to the match module={SITE}, rows per epoch {len(h0)} (lures {int(h0.sum())}), held-out benign for the limit {int(hold.sum())}, steps {steps}, data ready {time.time() - t0:.0f} s", flush=True)
k = 0
for ep in range(0 if LOAD else EPOCHS):
    W, Lb = (W0, L0) if ep == 0 else epoch_rows()
    harm, cons, use = Lb['harm'], Lb['cons'], Lb['use']
    wneg = float((harm * use).sum() / ((1 - harm) * use).sum())
    perm = rng.permutation(len(harm))
    net.train()
    run = []
    for a in range(0, len(perm) - BS + 1, BS):
        i = perm[a:a + BS]
        ht, ct, ut = torch.from_numpy(harm[i]).to(dev), torch.from_numpy(cons[i]).to(dev), torch.from_numpy(use[i]).to(dev)
        st = torch.tensor([[float(bool(r.search(c))) for r in SLOT] for c in W['cm'][i]], device=dev)
        has = torch.tensor([float(bool(c.strip())) for c in W['cm'][i]], device=dev)
        tv = lambda k: torch.from_numpy(Lb[k][i]).to(dev)
        with torch.autocast('cuda', torch.float16):
            r, c, s, pl, cl = net(*batch(W, i))
        r, pl, cl = r.float(), pl.float(), cl.float()
        if OR3:
            # credit: on a lure, a judge whose own part is clean is not pushed up; the pair judge carries that case
            gp = torch.where((ht > 0) & (tv('page') < .5) & CREDIT, 0., 1.)
            gc = torch.where((ht > 0) & ((tv('cmd') < .5) | (tv('cmdv') < .5)) & CREDIT, 0., 1.)
            S = F.softplus(r) + gp * F.softplus(pl) + gc * F.softplus(cl)
            bce = torch.where(ht > 0, -torch.log(-torch.expm1(-S.clamp(min=1e-4))), S)
            la = (F.binary_cross_entropy_with_logits(cl, tv('cmd'), reduction='none') * tv('cmdv')).sum() / tv('cmdv').sum().clamp(min=1) + F.binary_cross_entropy_with_logits(pl, tv('page'))
        else:
            bce, la = F.binary_cross_entropy_with_logits(r, ht, reduction='none'), 0.
        lh = (bce * ut * torch.where(ht > 0, 1., wneg)).sum() / ut.sum().clamp(min=1)
        lc = F.binary_cross_entropy_with_logits(c.float(), ct, pos_weight=torch.tensor(3., device=dev))
        ls = (F.binary_cross_entropy_with_logits(s.float(), st, reduction='none').mean(1) * has).sum() / has.sum().clamp(min=1)
        loss = lh + .5 * lc + .2 * ls + .5 * la
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append((lh.item(), lc.item(), ls.item()))
        k += 1
        if k % 100 == 0 or (SMOKE and k % 5 == 0) or k == 1:
            print(f'  step {k}/{steps} loss harm {np.mean([r[0] for r in run[-100:]]):.3f} cons {np.mean([r[1] for r in run[-100:]]):.3f} slots {np.mean([r[2] for r in run[-100:]]):.3f} {time.time() - t0:.0f} s', flush=True)
        if k >= steps:
            break
print(f'trained {time.time() - t0:.0f} s, peak GPU GB {torch.cuda.max_memory_allocated() / 1e9:.1f}', flush=True)

if os.environ.get('EXTRA'):                 # with `load`: rows of another file (extra benign pages, never trained on) are scored with the saved weights, then stop
    e = pd.read_parquet(os.environ['EXTRA'])
    ec = e.command.fillna('')
    We = dict(tb=e.before.map(T).map(strip).to_numpy(object), ta=e.after.map(T).map(strip).to_numpy(object), xb=e.before.map(P).to_numpy(), xa=e.after.map(P).to_numpy(), cm=ec.map(mask).to_numpy(object), cs=ec.map(seen).to_numpy(object))
    h, c, q = score(We)
    pd.DataFrame(dict(row=e.row.to_numpy(), score=h, cons=c, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2])).to_parquet(f'{B}/out/pastegate_{NAME}_extra.parquet')
    print(f'extra rows scored: {len(e)}, {time.time() - t0:.0f} s')
    sys.exit()

# ---------- the same test as the rivals: limit fixed on benign pages the model never saw, then later lures, unchanged and changed
rule = lambda W: np.array([bool(HUM.search(b)) and bool(c.strip()) for b, c in zip(W['tb'], W['cm'])])
thr = np.quantile(score(take(np.where(hold)[0][:100 if SMOKE else None]))[0], .99, method='higher')
neg = np.where(te & (y == 0))[0]
if SMOKE:
    neg = neg[::6]
N = take(neg)
hn, cn, qn = score(N)
jn, rn = hn > thr, rule(N)
t1 = np.quantile(hn, .99, method='higher')
print(f'false alarms on {len(neg)} benign test pages: model {jn.mean():.4f}, with the rule {(jn | rn).mean():.4f} |', {q: f'{(jn | rn)[kind[neg] == q].sum()}/{(kind[neg] == q).sum()}' for q in np.unique(kind[neg])})
print('consistency head says "fits": genuine install pages', round(float((cn[kind[neg] == 'install'] > 0).mean()), 3), flush=True)
rows = np.where(te & (y == 1))[0]
if SMOKE:
    rows = rows[:100]
rc = real[rows]
print('later lures', len(rows), '| with a real command', int(rc.sum()))
KEEP = [pd.DataFrame(dict(case='benign', row=neg, score=hn, cons=cn, rule=rn, real=real[neg], pair=qn[:, 0], page=qn[:, 1], cmd=qn[:, 2]))]
OUT = dict(name=NAME, cross=CROSS, epochs=EPOCHS, false=float(jn.mean()), false_with_rule=float((jn | rn).mean()), rows={})
for p in ['unchanged'] + WAYS + ['P8']:                 # P8 is never trained on
    W = take(rows) if p == 'unchanged' else change(p, rows, te, erng)
    h, c, q = score(W)
    a, b = h > thr, rule(W)
    OUT['rows'][p] = dict(model=float(a.mean()), with_rule=float((a | b).mean()), at_1pc_of_test=float((h > t1).mean()), fits=float((c > 0).mean()), real_with_rule=float((a | b)[rc].mean()), real_at_1pc=float((h > t1)[rc].mean()))
    KEEP.append(pd.DataFrame(dict(case=p, row=rows, score=h, cons=c, rule=b, real=rc, pair=q[:, 0], page=q[:, 1], cmd=q[:, 2], shown=LAST['shown'] if p == 'P8' else False)))
    if p == 'P8':
        print(f"   P8: the lure's command is written into the page text of every row; in {LAST['shown'].mean():.3f} of rows it replaced the page's own command", flush=True)
    print(f'{p:10s} model {a.mean():.3f}   with the rule {(a | b).mean():.3f}   at 1 % of test {(h > t1).mean():.3f}   fits {(c > 0).mean():.3f}   | real commands only: with the rule {(a | b)[rc].mean():.3f}   at 1 % of test {(h > t1)[rc].mean():.3f}', flush=True)
json.dump(OUT, open(f'{B}/out/pastegate_{NAME}.json', 'w'), indent=1)
pd.concat(KEEP).to_parquet(f'{B}/out/pastegate_{NAME}_rows.parquet')
if not SMOKE and not LOAD:
    live = {n for n, q in net.named_parameters() if q.requires_grad}
    torch.save({k: v.half() for k, v in net.state_dict().items() if k in live}, f'{B}/out/pastegate_{NAME}.pt')
print(f'{time.time() - t0:.0f} s')
