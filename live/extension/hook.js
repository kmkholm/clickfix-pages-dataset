// Runs inside the page: a text that a script writes to the clipboard is held and handed to guard.js; the page is told "copied" once the check is over.
(() => {
  let n = 0; const wait = new Map();
  const ask = text => new Promise(done => { const id = ++n; wait.set(id, done); dispatchEvent(new CustomEvent('pastegate:text', { detail: JSON.stringify({ id, text }) })) });
  addEventListener('pastegate:done', e => { const id = +e.detail, f = wait.get(id); if (f) { wait.delete(id); f() } });
  const C = window.Clipboard && Clipboard.prototype;
  if (C) {
    const write = C.write;
    C.writeText = function writeText(t) { return ask(String(t)) };
    C.write = async function (items) {
      for (const i of items || []) if (i.types.includes('text/plain')) return ask(await (await i.getType('text/plain')).text());
      return write.call(this, items);                                   // pictures and the like are not checked
    };
  }
  const exec = Document.prototype.execCommand;
  Document.prototype.execCommand = function execCommand(c, ...a) {
    if (!/^(copy|cut)$/i.test(c)) return exec.call(this, c, ...a);
    let text = null;                                                    // what the page would have copied, read without touching the clipboard
    const last = e => {
      if (e.defaultPrevented) text = e.clipboardData.getData('text/plain');
      else { const f = this.activeElement; text = f && 'value' in f && f.selectionStart !== f.selectionEnd ? f.value.slice(f.selectionStart, f.selectionEnd) : String(this.getSelection()) }
      e.clipboardData.clearData(); e.preventDefault(); e.stopImmediatePropagation();
    };
    const w = this.defaultView || window;
    w.addEventListener(c.toLowerCase(), last, { once: true });          // the window is reached last, after the page's own listeners
    const ok = exec.call(this, c, ...a);
    w.removeEventListener(c.toLowerCase(), last);
    if (text) ask(text);
    return ok;
  };
})();
