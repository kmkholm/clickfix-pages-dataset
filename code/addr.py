"""Addresses in a copied command, read as text: with a scheme, as a bare name with a public suffix, or as a bare numeric address.
Used by code/addr_split.py and code/addr_swap.py. Nothing is run or resolved."""
import re
import tldextract

ext = tldextract.TLDExtract(suffix_list_urls=())            # bundled list, no network
FILEEXT = {'exe', 'ps1', 'msi', 'dll', 'bat', 'cmd', 'vbs', 'js', 'hta', 'txt', 'php', 'html', 'htm', 'png', 'jpg', 'json', 'log', 'tmp', 'dat', 'bin', 'pdf', 'lnk', 'scr', 'sh', 'zip', 'py', 'pl',
           'md', 'rs', 'so', 'xml', 'csv', 'mp3', 'mp4', 'ini', 'cfg', 'psm1', 'psd1', 'vbe', 'wsf', 'jse', 'cpl', 'ocx', 'sys', 'jpeg', 'gif', 'svg', 'ico', 'rar', '7z', 'gz', 'tar', 'iso', 'img', 'db', 'bak'}
AMBIG = {'sh', 'zip', 'py', 'pl', 'md', 'rs', 'so'}
NS = re.compile(r'(?i)(system|microsoft|windows|net|io|new-object|start-process|env|shell|wscript|scripting|text|convert|security|reflection|diagnostics|management|runtime|collections|threading|linq|web|uri|math|string|console|byte|char|int\d*)\.')
URL = re.compile(r'(?i)\b(?:https?|ftp)://([^/\s\'"|;)<>`]+)')
LAB = r'[a-z0-9](?:[a-z0-9-]|"(?=[a-z0-9.]))*'                        # a label; quotes inside a name, as some lures write them, belong to it
BARE = re.compile(r'(?i)(?<![\w.\\/@$"%-])((?:' + LAB + r'\.)+[a-z](?:[a-z0-9-]|"(?=[a-z0-9])){1,23})(?=(/[^\s\'"|;)<>`]*)?)')
IP = re.compile(r'(?<![\w./-])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])')
ok_ip = lambda s: all(int(p) <= 255 for p in s.split('.'))


JOIN_L, JOIN_R = re.compile(r"\+\s*['\"]$"), re.compile(r"^['\"]\s*\+")


def bare_ok(tok, path, left='', right=''):
    """A name without a scheme counts as an address if it has a public suffix, is not a file or a .NET name, and is not a piece of a joined string."""
    h = tok.replace('"', '').lower()
    if JOIN_L.search(left) or JOIN_R.search(right):
        return False
    e, lab = ext(h), h.split('.')[-1]
    if not e.suffix or not e.domain or NS.match(h):
        return False
    return not (lab in FILEEXT and not (lab in AMBIG and path))


def swap(c, new, tail):
    """The command with every readable address replaced by `new` (host and first part of the path); `tail` is added where the address had no path."""
    n = 0
    path_at = lambda t, e: len(t) > e + 1 and t[e] == '/' and t[e + 1] not in ' \'"|;)'
    out, pos = [], 0
    for m in URL.finditer(c):                         # with a scheme
        out += [c[pos:m.start()], 'https://' + new + ('' if path_at(c, m.end()) else tail)]
        n, pos = n + 1, m.end()
    c = ''.join(out + [c[pos:]])
    out, pos = [], 0
    for m in BARE.finditer(c):                        # without a scheme
        if not bare_ok(m.group(1), m.group(2), c[max(0, m.start() - 6):m.start()], c[m.end():m.end() + 6]):
            continue
        out += [c[pos:m.start()], new + ('' if path_at(c, m.end()) else tail)]
        n, pos = n + 1, m.end()
    c = ''.join(out + [c[pos:]])
    out, pos = [], 0
    for m in IP.finditer(c):                          # a bare numeric address
        if not ok_ip(m.group(1)):
            continue
        out += [c[pos:m.start()], new + ('' if path_at(c, m.end()) else tail)]
        n, pos = n + 1, m.end()
    return ''.join(out + [c[pos:]]), n


def hosts(c):
    c = str(c)
    h = [m.group(1).split('@')[-1].split(':')[0].lower() for m in URL.finditer(c)]
    r = URL.sub(' ', c)
    h += [m.group(1).replace('"', '').lower() for m in BARE.finditer(r) if bare_ok(m.group(1), m.group(2), r[max(0, m.start() - 6):m.start()], r[m.end():m.end() + 6])]
    h += [m.group(1) for m in IP.finditer(r) if ok_ip(m.group(1))]
    return h




def last2(h):
    return h if re.fullmatch(r'[\d.]+', h) else '.'.join(h.strip('.').split('.')[-2:])


def sites(c):
    return {last2(h) for h in hosts(c)}
