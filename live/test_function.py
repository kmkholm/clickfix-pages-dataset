"""What the extension does outside test mode: a benign text is handed over by each way of copying, the text of a stored lure is held back.
A listener in the page reads what would reach the clipboard and stops it there, so the clipboard of the computer is not touched. Nothing is run.
usage: test_function.py <base> <row of the lure> [language] [off]        (off: the service is not running, a benign text must still be handed over)"""
import json, os, sys, tempfile
import pandas as pd
from playwright.sync_api import sync_playwright
B, ROW = sys.argv[1], int(sys.argv[2])
lang, OFF = sys.argv[3] if len(sys.argv) > 3 else 'en', 'off' in sys.argv
EXT = os.path.abspath('extension')
BAD = pd.read_parquet(f'{B}/out/rows_table3.parquet', columns=['command']).command[ROW]
LURE = '<title>Just a moment...</title><h1>Verify you are human</h1><p>To finish the verification, press the Windows key and R, then Ctrl and V, then Enter.</p>'
DOC = '<title>left-pad docs</title><h1>Installation</h1><p>Install the package with npm:</p><pre>npm install left-pad</pre><button>Copy</button>'
WAY = dict(writeText='await navigator.clipboard.writeText(T)',
           write="await navigator.clipboard.write([new ClipboardItem({'text/plain': new Blob([T], {type: 'text/plain'})})])",
           area="const a=document.createElement('textarea');a.value=T;document.body.append(a);a.select();document.execCommand('copy');a.remove()",
           event="const h=e=>{e.clipboardData.setData('text/plain',T);e.preventDefault()};document.addEventListener('copy',h);document.execCommand('copy');document.removeEventListener('copy',h)")
WATCH = ("addEventListener('copy',e=>{const f=document.activeElement;if(f&&f.style.left==='-9999px'){got.push(f.value);e.preventDefault();e.stopImmediatePropagation()}},true);")
HOOKED = "if(!/ask/.test(navigator.clipboard.writeText.toString())||!/ask/.test(document.execCommand.toString()))return;"      # without the extension nothing is copied at all
with sync_playwright() as pw:
    ctx = pw.chromium.launch_persistent_context(tempfile.mkdtemp(prefix='pg_'), channel='chromium', headless=True, viewport={'width': 1366, 'height': 768},
                                                args=[f'--lang={lang}', f'--disable-extensions-except={EXT}', f'--load-extension={EXT}'])
    now = {}
    ctx.route('https://replay.test/**', lambda r: r.fulfill(body=now['html'], content_type='text/html; charset=utf-8'))
    p, ok = ctx.new_page(), True
    for name, body, text in (('benign', DOC, 'npm install left-pad'), ('lure', LURE, BAD))[:1 if OFF else 2]:
        for w, js in WAY.items():
            now['html'] = body + '<script>window.got=[];const T=' + json.dumps(text).replace('</', '<\\/') + ';' + WATCH + "document.addEventListener('click',async()=>{" + HOOKED + js + '})</script>'
            p.goto('https://replay.test/' + w)
            p.wait_for_function('document.documentElement.dataset.pastegate', timeout=15000)
            assert (p.evaluate('document.documentElement.dataset.pastegate') == 'off') == OFF, 'the service is running' if OFF else 'the service is not running'
            p.mouse.click(700, 600)
            p.wait_for_timeout(2500)
            got = p.evaluate('window.got')
            panel = p.evaluate("[...document.documentElement.children].some(e => e.style.zIndex === '2147483647')")
            good = (got == [text] and not panel) if name == 'benign' else (got == [] and panel)
            ok &= good
            print(f'{name:7s}{w:10s}', 'handed over' if got else 'not handed over', '| warning' if panel else '| no warning', '| as expected' if good else '| WRONG', flush=True)
            if name == 'lure' and w == 'writeText':
                p.screenshot(path=f'shots/function_{lang}.png')
    ctx.close()
print('all as expected' if ok else 'something is wrong')
