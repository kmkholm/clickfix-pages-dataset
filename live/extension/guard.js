// Beside the page: sends the views and the held text to the service on this computer, then hands the text to the clipboard or shows the warning.
const M = k => chrome.i18n.getMessage(k), top_ = window === window.top;
const send = m => chrome.runtime.sendMessage(m).catch(() => null);

if (top_) {                                                             // the page as it looks before a click: once when it has settled, again when it has changed
  let t, last = 0;
  const later = () => { clearTimeout(t); t = setTimeout(async () => { if (document.hidden || panel) return; last = Date.now(); const r = await send({ do: 'view' }); if (r) document.documentElement.dataset.pastegate = r.ok ? 'view' : 'off' }, Math.max(600, 2500 - (Date.now() - last))) };
  addEventListener('load', later); document.addEventListener('visibilitychange', later);
  new MutationObserver(m => { if (m.some(x => x.target !== document.documentElement)) later() }).observe(document, { subtree: true, childList: true });
}

function put(text) {                                                    // the extension writes the text, since the page's own right to write may be over by now
  const a = document.createElement('textarea'), f = document.activeElement;
  a.value = text; a.style.cssText = 'position:fixed;left:-9999px;top:0'; document.documentElement.append(a); a.select();
  document.execCommand('copy'); a.remove(); f && f.focus && f.focus({ preventScroll: true });
}

addEventListener('pastegate:text', async e => {
  const { id, text } = JSON.parse(e.detail), t0 = performance.now();
  const v = text.trim() ? await send({ do: 'judge', text, host: location.host }) : null;
  if (v && v.flag) { if (top_) warn(v, text); else send({ do: 'warn', v, text }) }
  else if (!(v && v.test)) put(text);                                   // no answer from the service: the text is handed over as without the extension
  dispatchEvent(new CustomEvent('pastegate:done', { detail: String(id) }));
  if (v && v.test) document.documentElement.dataset.pastegateVerdict = JSON.stringify({ ...v, total: performance.now() - t0 });
});
chrome.runtime.onMessage.addListener(m => { if (m.do === 'warn' && top_) warn(m.v, m.text) });

let panel = null;
function warn(v, text) {
  panel?.remove();
  panel = document.createElement('div'); panel.style.cssText = 'all:initial;position:fixed;inset:0;z-index:2147483647';
  const s = panel.attachShadow({ mode: v.test ? 'open' : 'closed' }), rtl = M('@@bidi_dir') === 'rtl';
  s.innerHTML = `<style>
*{box-sizing:border-box}.back{position:fixed;inset:0;background:rgba(18,24,29,.62);display:flex;align-items:flex-start;justify-content:center;padding:9vh 20px 20px;overflow:auto}
.card{font:15.5px/1.5 "Segoe UI",Tahoma,sans-serif;color:#1d2328;background:#fff;width:600px;max-width:100%;border-top:8px solid #b0159b;box-shadow:0 14px 46px rgba(0,0,0,.42)}
.in{padding:22px 28px 24px}h1{font-size:22px;line-height:1.3;margin:0 0 8px;font-weight:650}p{margin:0 0 14px}
pre{direction:ltr;text-align:left;font:13.5px/1.45 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f6;border-inline-start:4px solid #c3ccd2;padding:10px 12px;margin:0 0 16px;max-height:112px;overflow:auto}
ul{margin:0 0 18px;padding-inline-start:20px}li{margin:3px 0}.b{display:flex;gap:12px;flex-wrap:wrap}button{font:600 15px "Segoe UI",Tahoma,sans-serif;padding:10px 20px;border:1.5px solid #22303a;background:#fff;color:#22303a;cursor:pointer}
button.main{background:#22303a;color:#fff}button:hover{background:#0d6f73;border-color:#0d6f73;color:#fff}button:focus-visible{outline:3px solid #0f9295;outline-offset:2px}
</style><div class="back" dir="${rtl ? 'rtl' : 'ltr'}"><div class="card" role="alertdialog" aria-modal="true" aria-labelledby="h"><div class="in"><h1 id="h"></h1><p id="p"></p><pre></pre><ul></ul><div class="b"><button class="main"></button><button class="go"></button></div></div></div></div>`;
  const q = x => s.querySelector(x);
  q('h1').textContent = M('title'); q('#p').textContent = M('advice'); q('pre').textContent = text.length > 700 ? text.slice(0, 700) + ' ...' : text;
  for (const k of v.why.length ? v.why : ['sum']) { const l = document.createElement('li'); l.textContent = M('why_' + k); q('ul').append(l) }
  q('.main').textContent = M('keep'); q('.go').textContent = M('anyway');
  const close = () => { panel.remove(); panel = null };
  q('.main').onclick = close; q('.go').onclick = e => { if (e.isTrusted && !v.test) put(text); close() };
  s.addEventListener('keydown', e => { if (e.key === 'Escape') close(); e.stopPropagation() });
  document.documentElement.append(panel); q('.main').focus();
}
