"""Write reads from every fitted model on the templates of validation reads, map all alike. generate.py PROFILE STEPS NAME..."""
import sys, time, pickle, subprocess, os, numpy as np, numba as nb
from common import *

@nb.njit(cache=True)
def draw(p):
    u = np.random.random()*p.sum(); s = 0.0
    for i in range(len(p)):
        s += p[i]
        if u < s: return i
    return len(p)-1

@nb.njit(cache=True)
def past(a, b, step, slope):
    """Group of the previous quality, with its change against the one before."""
    if not slope: return a//step
    m = a-b; return a//step*5 + (0 if m < -7 else 1 if m < -1 else 2 if m < 2 else 3 if m < 8 else 4)

@nb.njit(cache=True)
def sample(seed, ends, b, base, ln, grp, dim, fg, fl, fs, ff, d, rg, rl, sg, sl, zg, zl, ss, sf, f2, called, T, init, pi, pq, alpha, step, slope, call, qual, stop):
    np.random.seed(seed); o = 0; P = pq.shape[2]
    for r in range(len(ends)-1):
        c = draw(pi); k = -1; e1 = e2 = 93; prev = past(93, 93, step, slope); gone = False
        for t in range(ends[r], ends[r+1]):
            k = draw(init[c]) if k < 0 else draw(T[c, k])
            L = min(ln[t], RUN-1); g = grp[t]; G = rg[b[t], L]*fg[t]*sg[k, g]; S = rl[b[t], L]*fl[t]*sl[k, g]; z = min(1.0, .9/(G+S)); u = np.random.random(); chg = 0
            if u < G*z: chg = 1 + draw(np.exp(zg[g]))
            elif u < (G+S)*z: chg = -1 - draw(np.exp(zl[g]))
            n = max(0, ln[t] + chg); sub = -1
            if n and np.random.random() < min(.5, ss[k]*fs[t]*ln[t]): sub = np.random.randint(n)
            for j in range(n):
                tag = 30 if j == sub else (g*3 + (0 if j == 0 else 2 if j == n-1 else 1))*2 + (chg != 0 or (gone and j == 0))
                q = draw(pq[tag, d[t], prev, :, k]); e2 = e1; e1 = alpha[q]; prev = past(e1, e2, step, slope); qual[o] = alpha[q]; call[o] = draw(np.exp(called[dim[t]])) if j == sub else base[t]; o += 1
            if np.random.random() < min(.5, sf[k]*ff[t]*ln[t]):
                for _ in range(1 + draw(np.exp(f2))): q = draw(pq[31, d[t], prev, :, k]); e2 = e1; e1 = alpha[q]; prev = past(e1, e2, step, slope); qual[o] = alpha[q]; call[o] = np.random.randint(4); o += 1
            gone = n == 0
        stop[r] = o
    return o

def from_hmm(m, d, seed):
    x = m.prepare(d); fg, fl, fs, ff, dg = m.factors(x); N = int(d['len'].sum()*1.3)+1000; call, qual, stop = np.empty(N, np.uint8), np.empty(N, np.uint8), np.empty(len(d['ends'])-1, np.int64)
    a = (x['ends'], x['b'], d['base'].astype(np.int64), x['len'], x['grp'], x['dim'], fg, fl, fs, ff, dg, *m.run, *m.sg, *m.sz, m.ss, m.sf, m.f2, m.called, m.T, m.init, m.pi, np.exp(m.lq), m.alpha.astype(np.int64), m.prev, m.slope, call, qual, stop)
    t = time.time(); o = sample(seed, *a); return call[:o], qual[:o], stop, time.time()-t

def from_net(p, d, R, seed):
    import torch, torch.nn.functional as F; from net import Net, inputs
    z = torch.load(EX/f'{p}-net.pt', weights_only=False); used, qi = z['used'], z['qi']; nq = len(used); net = Net(nq); net.load_state_dict(z['state']); torch.set_num_threads(2); torch.manual_seed(seed)
    site, _ = inputs(d, R); n = np.diff(d['ends']); M = len(n); out = [([], []) for _ in range(M)]; T = n.max(); prev = torch.zeros(M, 12); prev[:, 10] = 1; pq = torch.full((M,), nq); h = None; t0 = time.time(); base, ln = d['base'].astype(int), d['len']
    order = np.argsort(-n); start = d['ends'][:-1][order]; n = n[order]
    with torch.no_grad():
        for t in range(T):
            A = int((n > t).sum()); i = start[:A] + t; e = net.site(torch.from_numpy(site[i])); o, h = net.gru(torch.cat([e, prev[:A], net.qe(pq[:A])], -1)[:, None], None if h is None else h[:, :A].contiguous()); zz = torch.cat([o[:, 0], e], -1)
            y = net.err(zz); chg = torch.multinomial(F.softmax(y[:, :7], -1), 1)[:, 0].numpy()-3; s = torch.multinomial(F.softmax(y[:, 7:11], -1), 1)[:, 0].numpy(); fo = torch.multinomial(F.softmax(y[:, 11:], -1), 1)[:, 0].numpy(); b = base[i]; m = np.maximum(0, ln[i]+chg); tot = m+fo
            calls = np.repeat(b[:, None], max(1, tot.max()), 1); wrong = (s != b) & (m > 0); at = np.array([np.random.randint(max(1, v)) for v in m]); calls[np.where(wrong)[0], at[wrong]] = s[wrong]; qs = np.zeros_like(calls); pq = pq[:A].clone()
            for j in range(tot.max()):
                a = np.where(tot > j)[0]; f = torch.zeros(len(a), 9); role = np.where(j >= m[a], 2, np.where(wrong[a] & (at[a] == j), 1, 0)); k = np.arange(len(a)); f[k, role] = 1; f[:, 3] = float(j == 0); f[:, 4] = min(j, 10)/5; f[:, 5] = torch.from_numpy((tot[a]-j == 1).astype(np.float32)); f[k, 7+np.sign(chg[a])] = 1
                q = torch.multinomial(F.softmax(net.qual(torch.cat([zz[a], net.qe(pq[a]), f], -1)), -1), 1)[:, 0]; pq[a] = q; qs[a, j] = used[q.numpy()]; fr = role == 2; calls[a[fr], j] = np.random.randint(4, size=fr.sum())
            for a in range(A): out[order[a]][0].append(calls[a, :tot[a]]); out[order[a]][1].append(qs[a, :tot[a]])
            prev = torch.zeros(A, 12); prev[np.arange(A), chg+3] = 1; prev[:, 7] = torch.from_numpy(wrong.astype(np.float32)); prev[:, 8] = torch.from_numpy((fo > 0).astype(np.float32)); prev[:, 9] = torch.from_numpy((tot == 0).astype(np.float32))
    c, q = [np.concatenate(o[0]) for o in out], [np.concatenate(o[1]) for o in out]; return np.concatenate(c).astype(np.uint8), np.concatenate(q).astype(np.uint8), np.cumsum([len(v) for v in c]), time.time()-t0

def write(p, name, call, qual, stop):
    L = np.array([65,67,71,84,78], np.uint8); f = EX/f'{p}={name}'; a = 0
    with open(f'{f}.fq', 'wb') as o:
        for r, b in enumerate(stop): o.write(b'@%d\n' % r + L[call[a:b]].tobytes() + b'\n+\n' + (qual[a:b]+33).astype(np.uint8).tobytes() + b'\n'); a = b
    root = f'data/train/{p}'; E = os.environ['EXPORT']; bin_ = '.pixi/envs/default/bin'
    subprocess.run(f"{bin_}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {root}/ref.fa {f}.fq 2>/dev/null | {bin_}/samtools view -b -F 2308 -o {f}.bam && {E} {f}.bam {root}/ref.fa {root}/truth.bin {f} 2>/dev/null", shell=True, check=True)
    for x in ('fq', 'bam'): os.remove(f'{f}.{x}')

if __name__ == '__main__':
    p, budget = sys.argv[1], int(float(sys.argv[2])); R = reference(p); va = load(EX/f'{p}-valid', R, budget, seed=11); tr = load(EX/f'{p}-train', R, budget, seed=12); vb = load(EX/f'{p}-valid', R, budget, seed=13)
    for n in sys.argv[3:]:
        if n in ('real', 'other'): d = va if n == 'real' else tr; call, q, stop, s = d['call'], d['q'], d['b0'][d['ends'][1:]], 0
        elif n.startswith('net'): call, q, stop, s = from_net(p, va, R, 1)
        else: call, q, stop, s = from_hmm(pickle.load(open(EX/f'{p}-{n}.pkl', 'rb')), va, 1)
        write(p, n, call, q, stop); print(p, n, f'{len(q)/1e6:.1f} Mb', f'{len(q)/1e6/max(s,1e-9):.2f} Mb/s' if s else '', flush=True)
