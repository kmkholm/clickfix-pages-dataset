// Takes the screenshots and talks to the service on this computer; nothing else is contacted.
const S = 'http://127.0.0.1:8765', SETTLE = 250;                        // the page is given 250 ms to change after the copy, as when the benign pages were collected
const sleep = ms => new Promise(r => setTimeout(r, ms));
const shot = async tab => (await fetch(await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 92 }))).blob();
const post = async (path, f, ms) => { const b = new FormData(); for (const k in f) b.append(k, f[k]); return (await fetch(S + path, { method: 'POST', body: b, signal: AbortSignal.timeout(ms) })).json() };
const badge = (on, id) => { chrome.action.setBadgeText({ text: on ? '' : 'off', tabId: id }); chrome.action.setBadgeBackgroundColor({ color: '#6b7780' }) };

async function view(tab) {
  if (!tab.active) return { ok: false };
  const b = await shot(tab), r = await post('/frame', { shot: b, width: tab.width }, 8000);
  await chrome.storage.session.set({ ['v' + tab.id]: { key: r.key, url: tab.url } });
  return { ok: true, ms: r.ms };
}
async function judge(m, tab) {
  const t0 = performance.now(); await sleep(SETTLE);
  const t1 = performance.now(), b = await shot(tab), t2 = performance.now(), k = (await chrome.storage.session.get('v' + tab.id))['v' + tab.id];
  const v = await post('/judge', { shot: b, width: tab.width, text: m.text.slice(0, 20000), host: m.host, before: k ? k.key : '' }, 15000), t3 = performance.now();
  v.ms.settle = t1 - t0; v.ms.capture = t2 - t1; v.ms.request = t3 - t2 - v.ms.service; v.ms.background = t3 - t0;
  return v;
}
chrome.runtime.onMessage.addListener((m, from, reply) => {
  const tab = from.tab;
  if (m.do === 'warn') { chrome.tabs.sendMessage(tab.id, m, { frameId: 0 }); return }
  (m.do === 'view' ? view(tab) : judge(m, tab)).then(r => { badge(true, tab.id); reply(r) }, e => { badge(false, tab.id); reply(m.do === 'view' ? { ok: false, why: String(e) } : null) });
  return true;
});
chrome.tabs.onRemoved.addListener(id => chrome.storage.session.remove('v' + id));
chrome.action.onClicked.addListener(() => chrome.tabs.create({ url: S }));
