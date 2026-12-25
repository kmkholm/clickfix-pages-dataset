"""Stored test events shown again as local pages in a real browser with the extension: the screenshot before the click, a click that copies the stored text, the screenshot after it.
The service must run in test mode, so that no text ever reaches the clipboard. Nothing is run and no other site is contacted.
usage: replay.py <base> <events per case, 0 = all> [shots]          (resumes; writes live/replay_rows.jsonl)"""
import json, os, sys, tempfile, time, urllib.request
import pandas as pd
from playwright.sync_api import sync_playwright
B, N, SHOTS = sys.argv[1], int(sys.argv[2]), 'shots' in sys.argv
assert json.load(urllib.request.urlopen('http://127.0.0.1:8765/health'))['test'], 'start the service in test mode'
L = json.load(open(f'{B}/live/replay_list.json', encoding='utf8'))
TEXT = pd.read_parquet(f'{B}/out/rows_table3.parquet', columns=['command']).command.fillna('').to_numpy(object)
OUT = f'{B}/live/replay_rows.jsonl'
done = {(x['case'], x['row']) for x in map(json.loads, open(OUT, encoding='utf8'))} if os.path.exists(OUT) else set()
by = {}
for x in L:
    by.setdefault(x['case'], []).append(x)
todo = [x for c in by.values() for x in (c[::max(1, len(c) // N)][:N] if N else c) if (x['case'], x['row']) not in done]
todo.sort(key=lambda x: x['row'] % 97)             # the cases are mixed, so that a slow minute does not fall on one of them
EXT = f'{B}/live/extension'.replace('/', os.sep)
PAGE = '''<!doctype html><title>replay</title><style>html,body{margin:0;background:#fff;overflow:hidden;height:100%}img{display:block;position:absolute;left:0;top:0}#a{visibility:hidden}</style>
<img id=b src=/b><img id=a src=/a><script>const t=TEXT;document.addEventListener('click',async()=>{const p=navigator.clipboard.writeText(t);document.getElementById('a').style.visibility='visible';await p})</script>'''
t0 = time.time()
with sync_playwright() as pw:
    ctx = pw.chromium.launch_persistent_context(tempfile.mkdtemp(prefix='pg_'), channel='chromium', headless=True, viewport={'width': 1366, 'height': 768},
                                                args=[f'--disable-extensions-except={EXT}', f'--load-extension={EXT}'])
    now = {}
    def serve(r):
        k = r.request.url.rsplit('/', 1)[1]
        if k in ('a', 'b'):
            r.fulfill(path=now['before' if k == 'b' else 'after'], content_type='image/webp')
        elif k == 'page':
            r.fulfill(body=PAGE.replace('TEXT', json.dumps(TEXT[now['command_row']]).replace('</', '<\\/')), content_type='text/html; charset=utf-8')
        else:
            r.fulfill(status=404, body='')
    ctx.route('https://replay.test/**', serve)
    ctx.route(lambda u: not u.startswith(('https://replay.test/', 'chrome-extension:', 'data:', 'about:', 'http://127.0.0.1:8765/')), lambda r: r.abort())
    p = ctx.new_page()
    for x in todo:
        now.update(x)
        try:
            p.goto('https://replay.test/page', wait_until='load')
            p.wait_for_function("document.documentElement.dataset.pastegate", timeout=15000)
            seen = p.evaluate("document.documentElement.dataset.pastegate")
            p.mouse.click(700, 500)
            p.wait_for_function("document.documentElement.dataset.pastegateVerdict", timeout=30000)
            v = json.loads(p.evaluate("document.documentElement.dataset.pastegateVerdict"))
        except Exception as e:
            print('not answered', x['case'], x['row'], str(e)[:160], flush=True)
            continue
        if SHOTS:
            p.wait_for_timeout(300)
            p.screenshot(path=f"{B}/live/shots/{x['case']}_{x['row']}.png")
        for k in ('text', 'host', 'at', 'slots'):
            v.pop(k)
        with open(OUT, 'a', encoding='utf8') as f:
            f.write(json.dumps(dict(case=x['case'], row=x['row'], stored=x['score'], seen=seen, **v)) + '\n')
        print(x['case'], x['row'], f"stored {x['score']:.2f} live {v['score']:.2f}", 'held back' if v['flag'] else 'passed', f"{v['total']:.0f} ms", {k: round(z) for k, z in v['ms'].items()}, flush=True)
    ctx.close()
print(f'{len(todo)} events, {time.time() - t0:.0f} s')
