"""Photograph benign pages before and after pressing a copy button. A human check is only photographed: nothing in it is pressed. No cookie banner is accepted."""
import asyncio, json, sys, os, io, hashlib, time, re
from PIL import Image
from playwright.async_api import async_playwright
B, kind, a, b, par = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); os.makedirs(B + '/data/shots_benign', exist_ok=True)
U = json.load(open(B + '/data/lists/benign_urls.json'))[{'site': 'sites', 'doc': 'docs', 'check': 'checks', 'dark': 'dark'}[kind]][a:b]; U = [u if u.startswith('http') else 'https://' + u for u in U]; out = f'{B}/data/benign_{kind}.jsonl'; done = set()
if os.path.exists(out): done = {x['url'] for x in map(json.loads, open(out, encoding='utf8')) if not re.search('Timeout|closed|Target', x.get('error', ''))}   # time-outs are tried again; the last line of an address counts
KEEP = set(U[:900])   # ordinary sites kept as images; the rest is only searched for human checks
CH = re.compile(r'just a moment|verify(ing)? you are (a )?human|checking your browser|attention required|not a robot|unusual traffic|security check|verify you are|press (and|&) hold|are you a robot|human verification|verification successful|needs to review the security', re.I)
FR = re.compile(r'challenges\.cloudflare\.com|recaptcha|hcaptcha|captcha-delivery|geo\.captcha|perimeterx|px-cdn|arkoselabs', re.I)
JS = r"""() => { const v = e => { const r = e.getBoundingClientRect(); return r.width > 4 && r.height > 4 }; const q = [...document.querySelectorAll('button,[role=button],clipboard-copy,[data-clipboard-text],a[class*=copy i],span[class*=copy i],div[class*=copy i]')].filter(e => v(e) && /copy|clipboard/i.test([e.className && e.className.baseVal === undefined ? e.className : '', e.getAttribute('aria-label'), e.title, e.id, (e.innerText || '').slice(0, 20), e.tagName].join(' ')) && !/copyright/i.test(e.innerText || '')); if (!q.length) return false; q[0].setAttribute('data-zz-copy', '1'); return true }"""
HOOK = r"""(() => { window.__zz = []; const put = t => { if (t) window.__zz.push(String(t)) };
 const C = { writeText: async t => { put(t) }, write: async it => { for (const i of it || []) { try { const b = await i.getType('text/plain'); put(await b.text()) } catch (e) {} } }, readText: async () => '', read: async () => [], addEventListener() {}, removeEventListener() {} };
 try { Object.defineProperty(navigator, 'clipboard', { get: () => C, configurable: true }) } catch (e) {}
 const old = document.execCommand; document.execCommand = function (c, ...a) { if (/^(copy|cut)$/i.test(c)) { const e = document.activeElement; let t = (e && 'value' in e && e.selectionStart !== e.selectionEnd) ? e.value.slice(e.selectionStart, e.selectionEnd) : String(getSelection()); let got = null; const ev = new Event('copy', { bubbles: true, cancelable: true }); ev.clipboardData = { setData: (k, v) => { if (/plain|^text$/i.test(k)) got = v }, clearData() {}, getData: () => '' }; (e || document).dispatchEvent(ev); put(got || t); return true } return old.call(document, c, ...a) } })()"""
def save(raw):
    im = Image.open(io.BytesIO(raw)).convert('RGB'); im = im.crop((0, 0, im.width, min(im.height, 1600))); h = hashlib.sha1(raw).hexdigest(); p = f'{B}/data/shots_benign/{h}.webp'
    if not os.path.exists(p): im.save(p, 'WEBP', quality=82, method=4)
    return h
async def one(br, u, f, st):
    c = await br.new_context(viewport={'width': 1366, 'height': 768}, accept_downloads=False, color_scheme='dark' if kind == 'dark' else 'light'); await c.add_init_script(HOOK); r = dict(url=u, kind=kind)
    try:
        p = await c.new_page(); p.set_default_timeout(9000); x = await p.goto(u, wait_until='domcontentloaded', timeout=18000); await p.wait_for_timeout(2500); r['status'] = x.status if x else None; r['final'] = p.url; r['title'] = (await p.title())[:150]
        t = (await p.evaluate('document.body ? document.body.innerText.slice(0, 1500) : ""')); r['text'] = t; fr = ' '.join(z.url for z in p.frames[1:]) + ' ' + ' '.join(await p.evaluate('[...document.scripts].map(s => s.src).slice(0, 60)'))
        r['challenge'] = bool(CH.search(r['title'] + ' ' + t[:700])) and (r['status'] in (403, 429, 503, 202, 405) or bool(FR.search(fr))); r['captcha_frame'] = sorted(set(m.lower() for m in FR.findall(fr)))
        if kind == 'site' and not r['challenge'] and u not in KEEP: r['text'] = t[:200]; return
        r['before'] = save(await p.screenshot(full_page=True, timeout=12000)); r['command'] = None; r['copied'] = False
        if not r['challenge'] and await p.evaluate(JS):
            try:
                e = p.locator('[data-zz-copy]').first; await e.click(timeout=4000); await p.wait_for_timeout(500); r['command'] = ((await p.evaluate('(window.__zz || []).slice(-1)[0] || ""')) or '')[:4000]; r['copied'] = bool(r['command'])
            except Exception as e: r['copy_error'] = str(e)[:80]
        else: await p.wait_for_timeout(700)
        r['after'] = save(await p.screenshot(full_page=True, timeout=12000))
    except Exception as e: r['error'] = str(e)[:120]
    finally:
        f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush(); st['n'] += 1; st['ch'] += bool(r.get('challenge')); st['cp'] += bool(r.get('copied')); st['er'] += 'error' in r
        try: await asyncio.wait_for(c.close(), 10)
        except Exception: pass
async def main():
    t0 = time.time(); st = dict(n=0, ch=0, cp=0, er=0); q = asyncio.Queue(); [q.put_nowait(u) for u in U if u not in done]
    async with async_playwright() as pw:
        br = await pw.chromium.launch(headless=True)
        with open(out, 'a', encoding='utf8') as f:
            async def w():
                while not q.empty():
                    u = q.get_nowait()
                    try: await asyncio.wait_for(one(br, u, f, st), 70)
                    except Exception as e: st['er'] += 1
                    if st['n'] % 50 == 0: print(round(time.time() - t0), 's', st, flush=True)
            await asyncio.gather(*[w() for _ in range(par)])
        await br.close()
    print('finished', kind, a, b, round(time.time() - t0), 's', st)
asyncio.run(main())
