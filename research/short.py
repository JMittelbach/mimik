"""Illumina model comparison on held-out flowcells. short.py quality|errors|net|tell DIR [PAIRS] [NAMES]"""
import sys, time, pickle, numpy as np, numba as nb
from pathlib import Path
DIR = Path('data/research'); L = 247; nb.set_num_threads(2)
SH = np.array([.02,.05,.1,.18,.28,.4,.55,.7,.85])

def load(split, pairs):
    z = np.load(DIR/f'ill-{split}.npz'); d = {k: z[k][:pairs] for k in ('q','st','cx','call')}
    ref = np.where((d['st'] == 1) & (d['cx'] < 16), d['cx'] & 3, d['call']).astype(np.int64); ref[ref > 3] = 0; d['ref'] = ref
    p = np.pad(ref, ((0,0),(0,0),(6,1))); at = lambda k: p[:, :, 6-k:6-k+L]
    d['near'] = ((at(2)*4+at(1))*4+at(0))*4+at(-1)                       # two before, itself, one after
    d['far'] = (((at(5)*4+at(4))*4+at(3))*256 + d['near'])                # five before: 16384
    return d
class Alpha:
    def __init__(s, q): s.used = np.unique(q); s.i = np.array([np.abs(s.used.astype(int)-v).argmin() for v in range(94)]); s.n = len(s.used)

@nb.njit(cache=True, fastmath=True)
def post(e, T, tb, init, gam, xi):
    """Forward-backward with transitions that change with the cycle block."""
    n, K = e.shape; f = np.empty((n, K)); s = np.empty(n); ex = np.empty((n, K)); ll = 0.0
    for t in range(n):
        m = e[t].max(); z = 0.0; A = T[tb[t]]
        for j in range(K):
            ex[t, j] = np.exp(max(e[t, j]-m, -500.0)); v = 0.0
            if t:
                for i in range(K): v += f[t-1, i]*A[i, j]
            else: v = init[j]
            f[t, j] = v*ex[t, j]; z += f[t, j]
        s[t] = z; ll += np.log(z)+m
        for j in range(K): f[t, j] /= z
    b = np.ones(K); nbk = np.empty(K); gam[n-1] = f[n-1]
    for t in range(n-2, -1, -1):
        A = T[tb[t+1]]
        for j in range(K): b[j] *= ex[t+1, j]/s[t+1]
        for i in range(K):
            v = 0.0
            for j in range(K): w = A[i, j]*b[j]; v += w; xi[tb[t+1], i, j] += f[t, i]*w
            nbk[i] = v
        for i in range(K): b[i] = nbk[i]; gam[t, i] = f[t, i]*b[i]
    return ll

@nb.njit(cache=True, parallel=True, fastmath=True)
def estep(q, d, tb, eb, lq, T, init, pi, nt):
    N, _, n = q.shape; _, C, B, K, _ = T.shape; nq = lq.shape[4]
    cq = np.zeros((nt,)+lq.shape); xi = np.zeros((nt,)+T.shape); i0 = np.zeros((nt,)+init.shape); cp = np.zeros((nt, C)); ll = np.zeros((nt))
    for th in nb.prange(nt):
        e = np.empty((n, K)); g = np.empty((2, C, n, K)); x = np.zeros((2, C, B, K, K)); l = np.zeros(C)
        for r in range(th, N, nt):
            l[:] = np.log(pi); x[:] = 0
            for m in range(2):
                for t in range(n):
                    pr = q[r, m, t-1] if t else nq
                    for k in range(K): e[t, k] = lq[m, eb[t], d[r, m, t], pr, q[r, m, t], k]
                for c in range(C): l[c] += post(e, T[m, c], tb, init[m, c], g[m, c], x[m, c])
            z = l.max(); w = np.exp(l-z); s = w.sum(); w /= s; ll[th] += z+np.log(s); cp[th] += w
            for c in range(C):
                if w[c] < 1e-5: continue
                for m in range(2):
                    xi[th, m, c] += w[c]*x[m, c]; i0[th, m, c] += w[c]*g[m, c, 0]
                    for t in range(n):
                        pr = q[r, m, t-1] if t else nq
                        for k in range(K): cq[th, m, eb[t], d[r, m, t], pr, q[r, m, t], k] += w[c]*g[m, c, t, k]
    return cq.sum(0), xi.sum(0), i0.sum(0), cp.sum(0), ll.sum()

def blocks(n):
    """The first ten cycles one by one, then blocks of 25."""
    c = np.arange(n); return np.where(c < 10, c, 10+(c-10)//25)

class Hidden:
    """Pair class, hidden state along each mate, quality from state, previous quality and sequence difficulty."""
    def __init__(s, C, K, D, B=10, E=1, fine=False, name=''): s.fine = fine; s.C, s.K, s.D, s.B, s.E, s.name = C, K, D, B, E, name
    def d(s, x): return s.of[x['far']] if s.D > 1 else np.zeros_like(x['far'])
    def fit(s, x, iters=14):
        q = s_q = None; s.a = Alpha(x['q']); q = s.a.i[x['q']].astype(np.int64); N, K, C = len(q), s.K, s.C; s.tb = np.arange(L)*s.B//L; s.eb = np.arange(L)*s.E//L
        if s.fine: s.eb = blocks(L); s.E = s.eb[-1]+1; s.tb = np.where(np.arange(L) < 10, 0, 1+np.arange(L)*(s.B-1)//L)
        if s.D > 1:
            r = x['q'].astype(float); r -= r.mean(2, keepdims=True); r -= r.mean(0, keepdims=True); ok = x['st'] < 2; k = x['far'][ok]; r = r[ok]; kn = k % 256; n0 = np.bincount(kn, minlength=256); p = np.bincount(kn, r, minlength=256)/np.maximum(n0, 1); n = np.bincount(k, minlength=16384); v = (np.bincount(k, r, minlength=16384)+40*p[np.arange(16384) % 256])/(n+40)
            o = np.argsort(v); s.of = np.zeros(16384, np.int64); s.of[o] = np.minimum((np.cumsum(n[o])/n.sum()*s.D).astype(int), s.D-1)
        d = s.d(x); mq = x['q'].mean(2); w = np.stack([np.apply_along_axis(lambda v: np.convolve(v, np.ones(9)/9, 'same'), 1, x['q'][:, m].astype(np.float32)) for m in (0, 1)], 1)
        z = np.searchsorted(np.quantile(w, (np.arange(1, K)/K)**1.3), w); rc = np.searchsorted(np.quantile(mq.sum(1), (np.arange(1, C)/C)**1.2), mq.sum(1)); s.pi = np.bincount(rc, minlength=C)/N
        s.T = np.empty((2, C, s.B, K, K)); s.init = np.empty((2, C, K)); cq = np.zeros((2, s.E, s.D, s.a.n+1, s.a.n, K))
        for m in (0, 1):
            for c in range(C):
                h = np.bincount(z[rc == c, m].ravel(), minlength=K)+5.; s.init[m, c] = h/h.sum(); s.T[m, c] = .93*np.eye(K)+.07*s.init[m, c]
            pr = np.concatenate([np.full((N, 1), s.a.n), q[:, m, :-1]], 1); np.add.at(cq[m], (np.broadcast_to(s.eb, pr.shape), d[:, m], pr, q[:, m], z[:, m]), 1)
        s.m(cq); last = -1e99
        for it in range(iters):
            cq, xi, i0, cp, ll = estep(q, d, s.tb, s.eb, s.lq, s.T, s.init, s.pi, 2); s.m(cq); s.pi = (cp+.5)/(cp+.5).sum(); s.init = (i0+.1)/(i0+.1).sum(2, keepdims=True); pool = xi.sum(2, keepdims=True); pool = pool/np.maximum(pool.sum(4, keepdims=True), 1e-9); xi += 10*pool+.001; s.T = xi/xi.sum(4, keepdims=True)
            if ll-last < 2e-5*q.size: break
            last = ll
        return s
    def m(s, cq):
        p1 = cq.sum((1, 2)); p0 = p1.sum(3, keepdims=True); p0 = (p0+.1)/(p0+.1).sum(2, keepdims=True); p1 = (p1+10*p0)/(p1.sum(2, keepdims=True)+10); p2 = cq.sum(1); p2 = (p2+15*p1[:, None])/(p2.sum(3, keepdims=True)+15); s.lq = np.log((cq+15*p2[:, None])/(cq.sum(4, keepdims=True)+15)+1e-9)
    def score(s, x): q = s.a.i[x['q']].astype(np.int64); return estep(q, s.d(x), s.tb, s.eb, s.lq, s.T, s.init, s.pi, 2)[4]/q.size
    def size(s): return s.lq.size+s.T.size
    def sample(s, x, seed): return gen(seed, s.d(x), s.tb, s.eb, np.cumsum(np.exp(s.lq), 4).copy(), np.cumsum(s.T, 4), np.cumsum(s.init, 2), np.cumsum(s.pi), s.a.used.astype(np.int64))

@nb.njit(cache=True)
def pick(c):
    u = np.random.random()*c[-1]
    for i in range(len(c)):
        if u < c[i]: return i
    return len(c)-1
@nb.njit(cache=True)
def gen(seed, d, tb, eb, Q, T, I, P, used):
    np.random.seed(seed); N, _, n = d.shape; nq = Q.shape[4]; out = np.empty((N, 2, n), np.uint8)
    for r in range(N):
        c = pick(P)
        for m in range(2):
            pr = nq
            k = pick(I[m, c])
            for t in range(n):
                if t: k = pick(T[m, c, tb[t], k])
                pr = pick(Q[m, eb[t], d[r, m, t], pr, :, k]); out[r, m, t] = used[pr]
    return out

class Current:
    """Shipped design: ten quality classes per mate, linked, and a Markov chain by class and block of ten cycles."""
    name = 'current'
    def cls(s, x): return np.stack([np.searchsorted(s.cut[m], x['q'][:, m].mean(1), side='left') for m in (0, 1)], 1)
    def fit(s, x):
        s.a = Alpha(x['q']); q = s.a.i[x['q']]; n = s.a.n; s.cut = [np.quantile(x['q'][:, m].mean(1), SH) for m in (0, 1)]; c = s.cls(x); s.J = np.zeros((10, 10)); np.add.at(s.J, (c[:, 0], c[:, 1]), 1); s.J = (s.J+.05)/(s.J+.05).sum(); s.b = np.arange(L)//10; t = np.zeros((2, 10, 25, n+1, n))
        for m in (0, 1): pr = np.concatenate([np.full((len(q), 1), n), q[:, m, :-1]], 1); np.add.at(t[m], (c[:, m][:, None], s.b[None], pr, q[:, m]), 1)
        p = t.sum((1, 2)); p = (p+.1)/(p+.1).sum(2, keepdims=True); pc = t.sum(2); pc = (pc+20*p[:, None])/(pc.sum(3, keepdims=True)+20); s.t = np.log((t+20*pc[:, :, None])/(t.sum(4, keepdims=True)+20)); return s
    def score(s, x):
        q = s.a.i[x['q']]; n = s.a.n; l = np.zeros((2, len(q), 10))
        for m in (0, 1):
            pr = np.concatenate([np.full((len(q), 1), n), q[:, m, :-1]], 1)
            for c in range(10): l[m, :, c] = s.t[m, c][s.b[None], pr, q[:, m]].sum(1)
        a = l[0][:, :, None]+l[1][:, None, :]+np.log(s.J); z = a.max((1, 2), keepdims=True); return (z[:, 0, 0]+np.log(np.exp(a-z).sum((1, 2)))).sum()/q.size
    def size(s): return s.t.size
    def sample(s, x, seed):
        g = np.random.default_rng(seed); N = len(x['q']); j = g.choice(100, N, p=s.J.ravel()); out = np.empty((N, 2, L), np.uint8); C = np.cumsum(np.exp(s.t), -1)
        for m, c in ((0, j//10), (1, j % 10)):
            pr = np.full(N, s.a.n)
            for t in range(L): row = C[m, c, s.b[t], pr]; pr = np.minimum((row < g.random((N, 1))*row[:, -1:]).sum(1), s.a.n-1); out[:, m, t] = s.a.used[pr]
        return out

class Tables(Current):
    """Shipped design with the first cycles kept apart and sequence difficulty as a second factor."""
    def __init__(s, D=6, name='tables', fine=True): s.D, s.name, s.fine = D, name, fine
    def d(s, x): return s.of[x['far']]
    def fit(s, x):
        super().fit(x); q = s.a.i[x['q']]; n = s.a.n; c = s.cls(x); L_ = np.arange(L); s.b = np.where(L_ < 10, L_, 9+L_//10) if s.fine else L_//10; B = s.b[-1]+1; h = Hidden(1, 1, s.D)
        r = x['q'].astype(float); r -= r.mean(2, keepdims=True); r -= r.mean(0, keepdims=True); ok = x['st'] < 2; k = x['far'][ok]; r = r[ok]; kn = k % 256; n0 = np.bincount(kn, minlength=256); p = np.bincount(kn, r, minlength=256)/np.maximum(n0, 1); m = np.bincount(k, minlength=16384); v = (np.bincount(k, r, minlength=16384)+40*p[np.arange(16384) % 256])/(m+40); o = np.argsort(v); s.of = np.zeros(16384, np.int64); s.of[o] = np.minimum((np.cumsum(m[o])/m.sum()*s.D).astype(int), s.D-1); d = s.d(x)
        t = np.zeros((2, 10, B, n+1, n)); g = np.zeros((2, s.D, n+1, n)); pr = np.concatenate([np.full((len(q), 2, 1), n), q[:, :, :-1]], 2)
        for m in (0, 1): np.add.at(t[m], (c[:, m][:, None], s.b[None], pr[:, m], q[:, m]), 1); np.add.at(g[m], (d[:, m], pr[:, m], q[:, m]), 1)
        p = t.sum((1, 2)); p = (p+.1)/(p+.1).sum(2, keepdims=True); pc = t.sum(2); pc = (pc+20*p[:, None])/(pc.sum(3, keepdims=True)+20); base = (t+20*pc[:, :, None])/(t.sum(4, keepdims=True)+20)
        s.g = (g+5*p[:, None])/(g.sum(3, keepdims=True)+5)/p[:, None]                       # effect of difficulty on each move
        s.full = base[:, :, :, None]*s.g[:, None, None]; s.full /= s.full.sum(5, keepdims=True); s.N = t.size+g.size; return s
    def score(s, x):
        q = s.a.i[x['q']]; n = s.a.n; l = np.zeros((2, len(q), 10)); d = s.d(x); lf = np.log(s.full+1e-12)
        for m in (0, 1):
            pr = np.concatenate([np.full((len(q), 1), n), q[:, m, :-1]], 1)
            for c in range(10): l[m, :, c] = lf[m, c][s.b[None], d[:, m], pr, q[:, m]].sum(1)
        a = l[0][:, :, None]+l[1][:, None, :]+np.log(s.J); z = a.max((1, 2), keepdims=True); return (z[:, 0, 0]+np.log(np.exp(a-z).sum((1, 2)))).sum()/q.size
    def size(s): return s.N
    def sample(s, x, seed):
        g = np.random.default_rng(seed); N = len(x['q']); j = g.choice(100, N, p=s.J.ravel()); out = np.empty((N, 2, L), np.uint8); C = np.cumsum(s.full, -1); d = s.d(x)
        for m, c in ((0, j//10), (1, j % 10)):
            pr = np.full(N, s.a.n)
            for t in range(L): row = C[m, c, s.b[t], d[:, m, t], pr]; pr = np.minimum((row < g.random((N, 1))*row[:, -1:]).sum(1), s.a.n-1); out[:, m, t] = s.a.used[pr]
        return out

def net(x, v, epochs=6):
    import torch, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(2); torch.manual_seed(1); a = Alpha(x['q']); H = 96
    class Net(nn.Module):
        def __init__(s): super().__init__(); s.q = nn.Embedding(a.n+1, 16); s.g = nn.GRU(16+36+2, H, batch_first=True); s.s = nn.Linear(H, H); s.o = nn.Sequential(nn.Linear(H, 64), nn.ReLU(), nn.Linear(64, a.n))
    N = Net()
    def feats(d):
        return np.pad(d['ref'], ((0,0),(0,0),(6,2))).astype(np.uint8)
    eye = np.eye(4, dtype=np.float32)
    def expand(r): return torch.from_numpy(np.concatenate([eye[r[..., 6-k:6-k+L]] for k in range(6, -3, -1)], -1))
    def loss(d, f, i):
        q = torch.from_numpy(a.i[d['q'][i]].astype(np.int64)); h = None; tot = 0
        for m in (0, 1):
            pr = torch.cat([torch.full((len(i), 1), a.n), q[:, m, :-1]], 1); e = torch.cat([N.q(pr), expand(f[i, m]), torch.full((len(i), L, 1), float(m)), (torch.arange(L)/L)[None, :, None].expand(len(i), L, 1)], 2)
            o, h = N.g(e, None if h is None else torch.tanh(N.s(h))); tot = tot+F.cross_entropy(N.o(o).reshape(-1, a.n), q[:, m].reshape(-1))/2
        return tot
    fx, fv = feats(x), feats(v); steps = epochs*(len(fx)//128); opt = torch.optim.Adam(N.parameters(), 3e-3); sc = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps+1, pct_start=.1); g = np.random.default_rng(1); t = time.time()
    for e in range(epochs):
        o = g.permutation(len(fx))
        for k in range(len(fx)//128): opt.zero_grad(); l = loss(x, fx, o[k*128:k*128+128]); l.backward(); nn.utils.clip_grad_norm_(N.parameters(), 1.); opt.step(); sc.step()
        with torch.no_grad(): r = np.mean([loss(v, fv, np.arange(k, min(k+256, len(fv)))).item() for k in range(0, len(fv)-255, 256)])
        print(f'net epoch {e} qualities {-r:.5f}, numbers {sum(p.numel() for p in N.parameters())/1e6:.2f}M, {time.time()-t:.0f} s', flush=True)
    N.eval(); T0 = time.time(); out = np.empty(v['q'].shape, np.uint8); torch.manual_seed(2)
    with torch.no_grad():
        for b in range(0, len(fv), 1000):
            f = expand(fv[b:b+1000]); n = len(f); h = None
            for m in (0, 1):
                pr = torch.full((n,), a.n); h = None if h is None else torch.tanh(N.s(h))
                for t in range(L): o, h = N.g(torch.cat([N.q(pr), f[:, m, t], torch.full((n, 1), float(m)), torch.full((n, 1), t/L)], 1)[:, None], h); pr = torch.multinomial(F.softmax(N.o(o[:, 0]), 1), 1)[:, 0]; out[b:b+n, m, t] = a.used[pr.numpy()]
    print(f'net sampling {out.size/1e6/(time.time()-T0):.2f} Mb/s'); np.save(DIR/'ill-net.npy', out)

def tell(v, w, sets):
    from sklearn.ensemble import HistGradientBoostingClassifier as GB; from sklearn.model_selection import KFold; from sklearn.metrics import roc_auc_score
    bad = np.zeros(16384, bool); rq = w['q'].astype(float)-w['q'].mean(2, keepdims=True); m = np.bincount(w['far'].ravel(), rq.ravel(), minlength=16384)/np.maximum(1, np.bincount(w['far'].ravel(), minlength=16384)); bad[np.argsort(m)[:1600]] = True
    def feat(q, x):
        q = q.astype(np.float32); o = []; b = bad[x['far']]
        for m in (0, 1):
            y = q[:, m]; z = y-y.mean(1, keepdims=True); s = (z*z).mean(1)+1e-3; o += [y.mean(1), s**.5, y.min(1), *np.quantile(y, (.05, .25, .5), axis=1), *[(z[:, k:]*z[:, :-k]).mean(1)/s for k in (1, 2, 5, 10, 25)], *[y[:, a:a+49].mean(1) for a in range(0, 245, 49)], np.abs(np.diff(y, axis=1)).mean(1), (np.diff(y, axis=1) == 0).mean(1), (y < 20).sum(1), (np.diff((y < 20).astype(int), axis=1) == 1).sum(1), (z*b[:, m]).sum(1)/np.maximum(1, b[:, m].sum(1))]
        return np.stack(o, 1)
    base = feat(v['q'], v)
    for n, (q, x) in sets.items():
        o = feat(q, x); X = np.concatenate([base, o]); y = np.r_[np.zeros(len(base)), np.ones(len(o))]; g = np.r_[np.arange(len(base)), np.arange(len(o))] % 5; p = np.zeros(len(y))
        for f in range(5): p[g == f] = GB(max_iter=150, random_state=1).fit(X[g != f], y[g != f]).predict_proba(X[g == f])[:, 1]
        i = [6, 7, 8, 9, 10, 19, 20]; print(f'{n:9s} AUC {roc_auc_score(y, p):.3f}  read 1 lag correlations 1,2,5,10,25 {np.round(o[:, 6:11].mean(0), 2)} drop in difficult sequence {o[:, 20].mean():.2f} (real {np.round(base[:, 6:11].mean(0), 2)} {base[:, 20].mean():.2f})', flush=True)

if __name__ == '__main__':
    what = sys.argv[1]; n = int(sys.argv[2]); x, v = load('train', n), load('valid', min(n//2, 12000))
    M = dict(tables=Tables(), fine=Hidden(8, 8, 8, fine=True, name='fine'), fine12=Hidden(12, 12, 8, fine=True, name='fine12'), current=Current(), h1=Hidden(8, 8, 1, name='h1'), ctx=Hidden(8, 8, 8, name='ctx'), ctx12=Hidden(12, 12, 8, name='ctx12'), ctxE=Hidden(8, 8, 8, E=3, name='ctxE'), small=Hidden(6, 6, 6, B=6, name='small'), one=Hidden(10, 1, 8, name='one'), c24=Hidden(24, 8, 8, name='c24'))
    if what == 'quality':
        for k in sys.argv[3:]: t = time.time(); m = M[k].fit(x); print(f'{k:8s} qualities {m.score(v):.5f} per base, numbers {m.size()/1e6:.2f}M, {time.time()-t:.0f} s', flush=True); pickle.dump(m, open(DIR/f'ill-{k}.pkl', 'wb'))
    if what == 'net': net(x, v)
    if what == 'tell':
        s = dict(real2=(x['q'][:len(v['q'])], {k: y[:len(v['q'])] for k, y in x.items()}))
        for k in sys.argv[3:]: s[k] = (np.load(DIR/'ill-net.npy') if k == 'net' else pickle.load(open(DIR/f'ill-{k}.pkl', 'rb')).sample(v, 3), v)
        tell(v, x, s)
