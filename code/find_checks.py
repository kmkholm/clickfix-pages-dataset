"""One light request per popular site: which of them answer a plain client with a genuine human check?
Every answer is saved at once; a run stops after <seconds> and the next run goes on from there.
usage: find_checks.py <base> <top> <part> <parts> <seconds>      |      find_checks.py <base> merge"""
import collections, glob, json, os, re, sys, threading, time, urllib.error, urllib.request
import concurrent.futures as cf

B = sys.argv[1]
LISTS = B + '/data/lists/benign_urls.json'
if sys.argv[2] == 'merge':
    R = {}
    for f in glob.glob(B + '/data/lists/checks_*.jsonl'):
        for l in open(f, encoding='utf8'):
            x = json.loads(l)
            R[x['d']] = x
    L = json.load(open(LISTS))
    C = [x for x in R.values() if x['kind']]
    L['checks'] = [x['d'] for x in C]
    L['check_kind'] = {x['d']: x['kind'] for x in C}
    json.dump(L, open(LISTS, 'w'), indent=0)
    print('asked', len(R), 'answered', sum(x['code'] is not None for x in R.values()), 'human checks', len(C), collections.Counter(x['kind'] for x in C))
    sys.exit()

top, part, parts, limit = map(int, sys.argv[2:6])
t0 = time.time()
cache = B + f'/data/lists/tranco_{top}.txt'
if not os.path.exists(cache):
    tid = json.load(open(LISTS))['tranco_id']
    b = urllib.request.urlopen(urllib.request.Request(f'https://tranco-list.eu/download/{tid}/{top}', headers={'User-Agent': 'research-client'}), timeout=40).read()
    open(cache, 'wb').write(b)
bad = re.compile(r'porn|xxx|sex|xvid|xnxx|hamster|adult|cam4|chaturb|stripch|bet|casino|slot|torrent|erome|hentai|nude|escort|onlyfans', re.I)
T = [l.split(',')[1].strip() for l in open(cache, encoding='utf8') if ',' in l]
T = [d for d in T if not bad.search(d)][part::parts]
out = B + f'/data/lists/checks_{part}of{parts}.jsonl'
done = {json.loads(l)['d'] for l in open(out, encoding='utf8')} if os.path.exists(out) else set()
T = [d for d in T if d not in done]
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/140.0 Safari/537.36', 'Accept': 'text/html', 'Accept-Language': 'en-US,en;q=0.8'}
w, lock, n = open(out, 'a', encoding='utf8'), threading.Lock(), [0, 0]


def one(d):
    if time.time() - t0 > limit:
        return
    code, kind, b = None, '', b''
    try:
        r = urllib.request.urlopen(urllib.request.Request('https://' + d, headers=UA), timeout=6)
        code, h, b = r.status, r.headers, r.read(40000)
    except urllib.error.HTTPError as e:
        code, h = e.code, e.headers
        try:
            b = e.read(40000)
        except Exception:
            pass
    except Exception:
        h = {}
    t = b.decode('utf8', 'replace')
    if (h.get('cf-mitigated') or '') == 'challenge' or '_cf_chl_opt' in t:
        kind = 'cloudflare'
    elif (h.get('x-datadome') and code in (403, 429)) or 'captcha-delivery.com' in t:
        kind = 'datadome'
    elif code in (403, 429, 405, 503) and re.search(r'px-captcha|perimeterx|hcaptcha|recaptcha|arkoselabs|awswaf|captcha', t, re.I):
        kind = 'other'
    with lock:
        w.write(json.dumps({'d': d, 'code': code, 'kind': kind}) + '\n')
        w.flush()
        n[0] += 1
        n[1] += bool(kind)


ex = cf.ThreadPoolExecutor(24)
[ex.submit(one, d) for d in T]
while time.time() - t0 < limit and n[0] < len(T):
    time.sleep(.5)
print(f'part {part}: asked {n[0]} of {len(T)} left, checks {n[1]}, {time.time() - t0:.0f} s', flush=True)
os._exit(0)
