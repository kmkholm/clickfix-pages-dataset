"""PasteGate on this computer: the trained detector behind a small Flask service that only 127.0.0.1 can reach.
/frame   a screenshot of the page as it is now (the extension sends one while the visitor reads); its text is read at once and kept
/judge   the screenshot after the copy and the copied text; answers with the three logits, the fused score and the time of each step
/        the last checks, and a form for checking two screenshots and a text by hand
Nothing is sent anywhere and nothing that was copied is ever run.
usage: service.py <base> <name> [port] [test]        (test: the extension never hands a text to the clipboard)"""
import ast, base64, collections, glob, io, json, os, queue, subprocess, sys, tempfile, threading, time, uuid
import numpy as np
from PIL import Image
from flask import Flask, abort, jsonify, render_template, request
import joblib, re, torch, torch.nn.functional as F
B, NAME = sys.argv[1], sys.argv[2]
PORT = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 8765
TEST = 'test' in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = {'1': 2.27, '0.5': 5.15}             # limits of the fused score for an accepted share of false alarms in percent
t0 = time.time()

# ---------- the detector: its own code, so that the live path cannot differ from the evaluated one
src = open(f'{B}/code/pastegate_vl.py', encoding='utf8').read()
G = {'__name__': 'pastegate_vl', 'B': B, 're': re, 'np': np, 'torch': torch, 'JPG': {}, 'dev': 'cuda'}
exec("import glob, io, os, torch.nn as nn, torch.nn.functional as F, transformers\nfrom PIL import Image\nfrom transformers import AutoModel, AutoProcessor\nfrom peft import LoraConfig, get_peft_model\nos.environ['HF_HUB_OFFLINE'] = '1'\ntransformers.logging.set_verbosity_error()", G)
for n in ast.parse(src).body:                 # text cleaning and action slots
    if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('strip', 'short', 'cut', 'SLOT'):
        exec(compile(ast.Module([n], []), 'pastegate_vl.py', 'exec'), G)
G['tfv'] = joblib.load(f'{HERE}/char_channel.joblib')
G['NW'] = len(G['tfv'].vocabulary_)
G['lin0'] = type('L', (), dict(coef_=np.zeros((1, G['NW'])), intercept_=np.zeros(1)))      # start values, replaced by the saved weights below
exec(compile(src.split('# ---------- model')[1].split('lora = [p for n, p')[0], 'pastegate_vl.py', 'exec'), G)
net = G['net']
cur, sd = dict(net.named_parameters()), torch.load(f'{B}/out/pastegate_{NAME}.pt')
assert set(sd) == {n for n, q in cur.items() if q.requires_grad}, 'saved weights do not match the model'
with torch.no_grad():
    for n, v in sd.items():
        cur[n].copy_(v.to(cur[n].dtype))
net.eval()
GPU = threading.Lock()


@torch.inference_mode()
def model(tb, ta, ib, ia, text):
    one = lambda s: np.array([s], object)
    W = dict(tb=one(G['strip'](tb)), ta=one(G['strip'](ta)), ib=one('b'), ia=one('a'), cm=one(G['cut'](G['short'](text))), cw=one(G['short'](text).lower()))
    with GPU:
        G['JPG'].update(b=ib, a=ia)
        r, c, s, p, m = net(W, np.array([0]))
        S = G['final'](r, p, m)
        return dict(score=S.item(), pair=r.item(), page=p.item(), cmd=m.item(), fit=c.item(), slots=torch.sigmoid(s[0]).tolist())


# ---------- the text reader of Windows, kept open
class Reader:
    def __init__(s, n=2):
        s.free = queue.Queue()
        for _ in range(n):
            p = subprocess.Popen(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', f'{HERE}/ocr_worker.ps1'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf8', bufsize=1, creationflags=0x08000000)
            assert p.stdout.readline().strip().lstrip('\ufeff') == '"ready"'
            s.free.put(p)

    def __call__(s, im):
        p = s.free.get()
        f = os.path.join(tempfile.gettempdir(), f'pastegate_{uuid.uuid4().hex}.bmp')
        try:
            im.save(f)
            p.stdin.write(f + '\n')
            p.stdin.flush()
            return json.loads(p.stdout.readline())
        finally:
            s.free.put(p)
            os.path.exists(f) and os.remove(f)


read = Reader()
FRAMES, LAST = collections.OrderedDict(), collections.deque(maxlen=30)


def view(b, width=0):
    """A screenshot in the pixels of the page: screens with scaled pixels are brought back, and a view wider than the training screens is brought to their width."""
    im = Image.open(io.BytesIO(b)).convert('RGB')
    w = width or im.width
    w = 1351 if w > 1400 else w
    if abs(im.width - w) > 1:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    return im.crop((0, 0, im.width, min(768, im.height)))


def frame(b, width=0):
    t = time.perf_counter()
    im = view(b, width)
    c = Image.new('RGB', (1351, 768), (255, 255, 255))                    # the window that the detector was trained on
    c.paste(im.crop((0, 0, min(1351, im.width), im.height)), (0, 0))
    o = io.BytesIO()
    c.resize((448, 256), Image.LANCZOS).save(o, 'JPEG', quality=88)       # as in code/thumbs.py
    t1 = time.perf_counter()
    x = dict(jpg=o.getvalue(), text=read(im))
    x['ms'] = dict(picture=1e3 * (t1 - t), read=1e3 * (time.perf_counter() - t1))
    return x


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 40 * 2 ** 20


@app.before_request
def guard():
    o = request.headers.get('Origin', '')
    if request.host.split(':')[0] not in ('127.0.0.1', 'localhost') or (o and not o.startswith(('chrome-extension://', f'http://127.0.0.1:{PORT}'))):
        abort(403)                            # web pages must not talk to the detector


@app.post('/frame')
def put_frame():
    k = uuid.uuid4().hex
    FRAMES[k] = frame(request.files['shot'].read(), int(float(request.form.get('width', 0))))
    while len(FRAMES) > 40:
        FRAMES.popitem(last=False)
    return jsonify(key=k, ms=FRAMES[k]['ms'])


def judge(b, a, text, host, limit):
    t = time.perf_counter()
    v = model(b['text'], a['text'], b['jpg'], a['jpg'], text)
    lim = LIMIT[limit]
    v.update(limit=lim, flag=v['score'] > lim, host=host, text=text[:600], at=time.strftime('%H:%M:%S'), test=TEST,
             why=[k for k in ('page', 'pair', 'cmd') if F.softplus(torch.tensor(v[k])).item() > lim], ms=dict(a['ms'], model=1e3 * (time.perf_counter() - t)))
    v['ms']['service'] = sum(v['ms'].values())
    LAST.appendleft(dict(v, before=base64.b64encode(b['jpg']).decode(), after=base64.b64encode(a['jpg']).decode()))
    return v


@app.post('/judge')
def put_judge():
    a = frame(request.files['shot'].read(), int(float(request.form.get('width', 0))))
    b = FRAMES.get(request.form.get('before', ''))
    v = judge(b or a, a, request.form['text'], request.form.get('host', ''), request.form.get('limit', '1'))
    return jsonify(dict(v, had_before=b is not None))


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        b = frame(request.files['before'].read())
        a = frame(request.files['after'].read()) if request.files.get('after') else b
        judge(b, a, request.form.get('text', ''), 'checked by hand', request.form.get('limit', '1'))
    return render_template('home.html', last=list(LAST), limits=LIMIT, name='PasteGate')


@app.get('/health')
def health():
    return jsonify(ok=True, test=TEST)


if __name__ == '__main__':
    w = Image.new('RGB', (1351, 768), (255, 255, 255))
    o = io.BytesIO()
    w.save(o, 'PNG')
    for _ in range(3):                        # the first passes on the card are slower
        x = frame(o.getvalue())
        model('', '', x['jpg'], x['jpg'], 'npm install left-pad')
    print(f'ready after {time.time() - t0:.0f} s on http://127.0.0.1:{PORT}, GPU GB {torch.cuda.max_memory_allocated() / 1e9:.1f}{", test mode" if TEST else ""}', flush=True)
    app.run('127.0.0.1', PORT, threaded=True)
