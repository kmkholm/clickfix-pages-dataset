"""Frozen ResNet-50 and EfficientNet-B0 features of the common window (first 1351 x 768 pixels), plus plain image properties.
Threads only decode; resizing, properties and both networks run on the graphics card. Resumes by image name."""
import collections, concurrent.futures as cf, os, sys, time, numpy as np, torch, torch.nn.functional as F, torchvision as tv
from PIL import Image
B, LIM = sys.argv[1], int(sys.argv[2]); t0 = time.time(); P = B + '/out/embed.npz'
L = [l.strip() for l in open(B + '/out/images.txt', encoding='utf8') if l.strip()]; ids = [os.path.splitext(os.path.basename(p.replace('\\', '/')))[0] for p in L]
old = dict(np.load(P)) if os.path.exists(P) else None; done = set(old['id'].tolist()) if old else set(); todo = [(i, p) for i, p in zip(ids, L) if i not in done]
def load(a):
    im = Image.open(a[1]).convert('RGB'); s = im.size; c = np.full((768, 1351, 3), 255, np.uint8); x = np.asarray(im.crop((0, 0, min(1351, s[0]), min(768, s[1])))); c[:x.shape[0], :x.shape[1]] = x; return a[0], c, s
def props(x):   # x: batch, 3, 768, 1351 in 0..1
    g = (x * x.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1); h = (g[:, 1:-1, 1:-1] * 4 - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]).abs().flatten(1); f = lambda z: z.reshape(len(x), -1)
    return torch.cat([x.mean((2, 3)), x.std((2, 3)), torch.stack([h.mean(1), h.std(1), (h > .05).float().mean(1), (h < .002).float().mean(1), f(g[:, :, -12:]).mean(1), f(g[:, :, -12:]).std(1), f(g[:, -12:]).mean(1), f(g[:, -12:]).std(1)], 1)], 1)
r = tv.models.resnet50(weights='IMAGENET1K_V2'); r.fc = torch.nn.Identity(); e = tv.models.efficientnet_b0(weights=None); s = torch.load(torch.hub.get_dir() + '/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth', map_location='cpu', weights_only=True); e.load_state_dict(s); e.classifier = torch.nn.Identity()
r, e = r.eval().cuda(), e.eval().cuda(); M, S = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).cuda(), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).cuda(); O = collections.defaultdict(list); BS = 24; W = 5
with torch.inference_mode(), cf.ThreadPoolExecutor(W) as ex:
    q = collections.deque(ex.submit(load, a) for a in todo[:BS * 3]); k = len(q)
    while q and time.time() - t0 < LIM:
        b = [q.popleft().result() for _ in range(min(BS, len(q)))]; q.extend(ex.submit(load, a) for a in todo[k:k + BS]); k += BS
        x = torch.from_numpy(np.stack([z[1] for z in b])).cuda().permute(0, 3, 1, 2).float() / 255; O['prop'].append(torch.cat([props(x), torch.tensor([z[2] for z in b]).cuda().float()], 1).cpu().numpy())
        y = (F.interpolate(x, (256, 448), mode='bilinear', antialias=True, align_corners=False) - M) / S
        with torch.autocast('cuda', torch.float16): u, v = r(y), e(y)
        z = F.interpolate(F.interpolate(x, (72, 126), mode='bilinear', antialias=True, align_corners=False), (256, 448), mode='bilinear', align_corners=False)   # letters and their edges are gone, only the layout is left
        with torch.autocast('cuda', torch.float16): O['r50blur'].append(r((z - M) / S).float().cpu().numpy())
        O['r50'].append(u.float().cpu().numpy()); O['eb0'].append(v.float().cpu().numpy()); O['id'] += [z[0] for z in b]
    [z.cancel() for z in q]
if O['id']:
    n = dict(id=np.array(O['id']), **{k: np.concatenate(O[k]) for k in ('r50', 'eb0', 'r50blur', 'prop')})
    if old: n = {k: np.concatenate([old[k], n[k]]) for k in n}
    assert np.isfinite(n['r50']).all() and np.isfinite(n['eb0']).all(); np.savez(P + '.tmp.npz', **n); os.replace(P + '.tmp.npz', P)
print('new', len(O['id']), 'left', len(todo) - len(O['id']), f'{time.time() - t0:.0f} s', 'peak GB', round(torch.cuda.max_memory_allocated() / 1e9, 2))
