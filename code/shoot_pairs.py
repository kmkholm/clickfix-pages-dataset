"""Benign page + command pairs: press every copy button of a documentation page (at most 12). The copied text is caught inside the page (never the system clipboard); nothing is run."""
import asyncio, json, sys, os, io, hashlib, time
from PIL import Image
from playwright.async_api import async_playwright
B, par = sys.argv[1], int(sys.argv[2]); out = B + '/data/benign_pairs.jsonl'
old = {}
for l in open(B + '/data/benign_doc.jsonl', encoding='utf8'):
    x = json.loads(l); old[x['url']] = x
U = [u if u.startswith('http') else 'https://' + u for u in json.load(open(B + '/data/lists/benign_urls.json'))['docs']]
U = [u for u in U if u not in old or old[u].get('copied') or 'error' in old[u] or old[u].get('copy_error')]   # pages already seen without a copy button are skipped
if os.environ.get('LIST'):                      # another list of pages and another output file: LIST=<json list of addresses> OUT=<file name in data/>
    U, out = json.load(open(os.environ['LIST'], encoding='utf8')), B + '/data/' + os.environ['OUT']
done = {json.loads(l)['url'] for l in open(out, encoding='utf8') if l.endswith('}\n')} if os.path.exists(out) else set()
MAXB = int(os.environ.get('MAXB', 12))          # copy buttons pressed on one page
JS = r"""(m) => { const v = e => { const r = e.getBoundingClientRect(); return r.width > 4 && r.height > 4 }; const q = [...document.querySelectorAll('button,[role=button],clipboard-copy,[data-clipboard-text],a[class*=copy i],span[class*=copy i],div[class*=copy i]')].filter(e => v(e) && /copy|clipboard/i.test([e.className && e.className.baseVal === undefined ? e.className : '', e.getAttribute('aria-label'), e.title, e.id, (e.innerText || '').slice(0, 20), e.tagName].join(' ')) && !/copyright/i.test(e.innerText || '')); q.slice(0, m).forEach((e, i) => e.setAttribute('data-zz-copy', String(i))); return Math.min(q.length, m) }"""
HOOK = r"""(() => { window.__zz = []; const put = t => { if (t) window.__zz.push(String(t)) };
 const C = { writeText: async t => { put(t) }, write: async it => { for (const i of it || []) { try { const b = await i.getType('text/plain'); put(await b.text()) } catch (e) {} } }, readText: async () => '', read: async () => [], addEventListener() {}, removeEventListener() {} };
 try { Object.defineProperty(navigator, 'clipboard', { get: () => C, configurable: true }) } catch (e) {}
 const old = document.execCommand; document.execCommand = function (c, ...a) { if (/^(copy|cut)$/i.test(c)) { const e = document.activeElement; let t = (e && 'value' in e && e.selectionStart !== e.selectionEnd) ? e.value.slice(e.selectionStart, e.selectionEnd) : String(getSelection()); let got = null; const ev = new Event('copy', { bubbles: true, cancelable: true }); ev.clipboardData = { setData: (k, v) => { if (/plain|^text$/i.test(k)) got = v }, clearData() {}, getData: () => '' }; (e || document).dispatchEvent(ev); put(got || t); return true } return old.call(document, c, ...a) } })()"""
def save(raw):
    im = Image.open(io.BytesIO(raw)).convert('RGB'); im = im.crop((0, 0, im.width, min(im.height, 1600))); h = hashlib.sha1(raw).hexdigest(); p = f'{B}/data/shots_benign/{h}.webp'
    if not os.path.exists(p): im.save(p, 'WEBP', quality=82, method=4)
    return h
async def one(br, u, f, st):
    c = await br.new_context(viewport={'width': 1366, 'height': 768}, accept_downloads=False); await c.add_init_script(HOOK); r = dict(url=u, commands=[])
    try:
        p = await c.new_page(); p.set_default_timeout(8000); x = await p.goto(u, wait_until='domcontentloaded', timeout=18000); await p.wait_for_timeout(2200); r['status'] = x.status if x else None; r['title'] = (await p.title())[:150]
        n = await p.evaluate(JS, MAXB); r['buttons'] = n
        if n:
            r['before'] = save(await p.screenshot(full_page=True, timeout=12000))
            for i in range(n):
                try:
                    await p.locator(f'[data-zz-copy="{i}"]').first.click(timeout=2500)
                    await p.wait_for_timeout(250)
                    if i == 0: r['after'] = save(await p.screenshot(full_page=True, timeout=12000))
                except Exception: pass
            got = await p.evaluate('window.__zz || []'); seen = []
            for t in got:
                t = t[:4000]
                if t.strip() and t not in seen: seen.append(t)
            r['commands'] = seen
    except Exception as e: r['error'] = str(e)[:120]
    finally:
        f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush(); st['n'] += 1; st['pairs'] += len(r['commands']); st['er'] += 'error' in r
        try: await asyncio.wait_for(c.close(), 10)
        except Exception: pass
async def main():
    t0 = time.time(); st = dict(n=0, pairs=0, er=0); q = asyncio.Queue(); [q.put_nowait(u) for u in U if u not in done]; print('pages to visit', q.qsize(), flush=True)
    async with async_playwright() as pw:
        br = await pw.chromium.launch(headless=True)
        with open(out, 'a', encoding='utf8') as f:
            async def w():
                while not q.empty():
                    u = q.get_nowait()
                    try: await asyncio.wait_for(one(br, u, f, st), 80)
                    except Exception: st['er'] += 1
                    if st['n'] % 50 == 0: print(round(time.time() - t0), 's', st, flush=True)
            await asyncio.gather(*[w() for _ in range(par)])
        await br.close()
    print('finished pairs', round(time.time() - t0), 's', st)
asyncio.run(main())
