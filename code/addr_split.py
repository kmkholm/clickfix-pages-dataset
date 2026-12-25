"""Later lures split by the address in the copied command, from the stored scores of vl2 (no model run). Run from the base folder: addr_split.py <json out>"""
import re, sys, os, json, collections
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from addr import hosts, sites
R = pd.read_parquet('out/rows_table3.parquet').reset_index(drop=True)
V = pd.read_parquet('out/pastegate_vl2_rows.parquet')
tr = R[(R.y == 1) & (~R.test)]; te_rows = V[V.case == 'unchanged'].row.to_numpy()
train_sites = set().union(*[sites(c) for c in tr.command])
PUB = {'jsdelivr.net','vercel.app','amazonaws.com','gitlab.com','workers.dev','github.com','githubusercontent.com','github.io','pages.dev','netlify.app','cloudfront.net','windows.net','web.app','firebaseapp.com','r2.dev','dropbox.com','dropboxusercontent.com','discordapp.com','discord.com','pastebin.com','bitbucket.org','herokuapp.com','onrender.com','azurewebsites.net','b-cdn.net','digitaloceanspaces.com','googleapis.com','google.com','supabase.co','unpkg.com','cloudflare.com','azureedge.net','fastly.net','glitch.me','replit.app','repl.co','surge.sh','backblazeb2.com','wasabisys.com','archive.org','mediafire.com','mega.nz','gitee.com','codeberg.org','sourceforge.net','blogspot.com','wordpress.com','notion.site','sharepoint.com','live.com','1drv.ms','telegra.ph','t.me','catbox.moe','transfer.sh','ngrok.io','ngrok-free.app','trycloudflare.com','hf.space','huggingface.co','npmjs.com','cdnjs.com','rawgit.com','statically.io','gitlab.io','framer.app','webflow.io','wixsite.com','deno.dev','fly.dev','railway.app','koyeb.app','vercel.com','netlify.com','firebasestorage.app','appspot.com','cloudfunctions.net','run.app','azurestaticapps.net','oraclecloud.com','aliyuncs.com','myqcloud.com','r2.cloudflarestorage.com','cloudflarestorage.com','bunnycdn.com','bunny.net','linodeobjects.com','vultrobjects.com','scw.cloud','storjshare.io','ipfs.io','dweb.link','filebin.net','gofile.io','anonfiles.com','pixeldrain.com','paste.ee','rentry.co','hastebin.com','ghostbin.com','controlc.com','jsfiddle.net','codepen.io','codesandbox.io','stackblitz.com','csb.app','lovable.app','bolt.new','v0.dev','gist.github.com','sharepoint.com'}
PUB = PUB - {'google.com', 't.me'}
cmd = R.command.reindex(te_rows).to_numpy(); S = [sites(c) for c in cmd]
g = [str(c) for c in cmd if 'google.com' in sites(c)]; print('google.com examples:', [re.sub(r'\s+', ' ', x)[:150] for x in g[:3]], '| distinct', len(set(g)))
print('t.me examples:', [re.sub(r'\s+', ' ', str(c))[:150] for c in cmd if 't.me' in sites(c)][:2])
has = np.array([len(s) > 0 for s in S]); pub = np.array([len(s & PUB) > 0 for s in S]); new = np.array([len(s) > 0 and not (s & train_sites) for s in S])
print('test lures', len(S), 'with address', int(has.sum()), 'no address', int((~has).sum()), '| training lure cmds', len(tr), 'with address', sum(len(sites(c)) > 0 for c in tr.command), 'sites in training cmds', len(train_sites))
print('public', int(pub.sum()), 'new only', int(new.sum()), 'public&new', int((pub & new).sum()), '| training lure cmds on public', sum(len(sites(c) & PUB) > 0 for c in tr.command))
cnt = collections.Counter(s for x in S for s in (x & PUB)); print('public services (test):', cnt.most_common())
cnt2 = collections.Counter(s for c in tr.command for s in (sites(c) & PUB)); print('public services (train):', cnt2.most_common())
print('no-address examples:', [str(c)[:70] for c in cmd[~has][:6]])
allc = collections.Counter(s for x in S for s in x); print('top test sites:', allc.most_common(14))
lim = lambda s, fa=.01: np.sort(s)[::-1][int(np.floor(fa * len(s)))]
B = V[V.case == 'benign']; out = {}
def rate(case, col, mask):
    d = V[V.case == case].set_index('row').reindex(te_rows); return 100 * float((d[col].to_numpy()[mask] > lim(B[col].to_numpy())).mean())
for name, mk in [('public', pub), ('new', new), ('none', ~has), ('all', np.ones(len(S), bool))]:
    out[name] = dict(n=int(mk.sum()), E0=rate('unchanged', 'score', mk), E7=rate('P7', 'score', mk), E8=rate('P8', 'score', mk), cmd8=rate('P8', 'cmd', mk), cmd7=rate('P7', 'cmd', mk), pair7=rate('P7', 'pair', mk), pair8=rate('P8', 'pair', mk))
    print(name, {k: (round(v, 1) if k != 'n' else v) for k, v in out[name].items()})
d8 = V[V.case == 'P8'].set_index('row').reindex(te_rows); th = lim(B.score.to_numpy())
for svc in [s for s, _ in cnt.most_common()]:
    mk = np.array([svc in s for s in S]); print('  E8', svc, int(mk.sum()), 'detected', int((d8.score.to_numpy()[mk] > th).sum()))
miss = ~(d8.score.to_numpy() > th); print('missed in E8', int(miss.sum()), [sorted(S[i]) for i in np.where(miss)[0]])
bc = R.command.reindex(B.row.to_numpy()); bs = [sites(c) for c in bc]; print('benign events', len(bs), 'on public', sum(len(s & PUB) > 0 for s in bs), collections.Counter(x for s in bs for x in (s & PUB)).most_common(8))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
