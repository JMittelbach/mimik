"""Read classes over hidden error states. With one class and fixed states this is the design Mimik shipped."""
import numpy as np, numba as nb
from common import *

@nb.njit(cache=True, fastmath=True)
def posterior(e, T, init, gam, xi):
    n, K = e.shape
    if T[0, 0] == 1.0:   # states never change: exact sum in logs
        v = np.log(init)
        for t in range(n): v = v + e[t]
        m = v.max(); w = np.exp(v - m); z = w.sum(); gam[:] = w / z
        return m + np.log(z)
    f = np.empty((n, K)); c = np.empty(n); ex = np.empty((n, K)); ll = 0.0
    for t in range(n):
        m = e[t].max(); s = 0.0
        for j in range(K):
            ex[t, j] = np.exp(max(e[t, j] - m, -500.0)); v = 0.0
            if t:
                for i in range(K): v += f[t-1, i] * T[i, j]
            else: v = init[j]
            f[t, j] = v * ex[t, j]; s += f[t, j]
        for j in range(K): f[t, j] /= s
        c[t] = s; ll += np.log(s) + m
    b = np.ones(K); nbk = np.empty(K); gam[n-1] = f[n-1]
    for t in range(n-2, -1, -1):
        for j in range(K): b[j] *= ex[t+1, j] / c[t+1]
        for i in range(K):
            v = 0.0
            for j in range(K): w = T[i, j] * b[j]; v += w; xi[i, j] += f[t, i] * w
            nbk[i] = v
        for i in range(K): b[i] = nbk[i]; gam[t, i] = f[t, i] * b[i]
    return ll

@nb.njit(cache=True, fastmath=True)
def emissions(a, b, b0, clean, base, ln, grp, chg, sub, forn, fg, fl, fs, ff, d, tag, pg, q, run_g, run_l, st_g, st_l, sz_g, sz_l, st_s, st_f, f2, called, dim, lq, ee, eq):
    K = st_s.shape[0]
    for t in range(a, b):
        i = t - a
        for k in range(K): ee[i, k] = 0.0; eq[i, k] = 0.0
        if not clean[t]: continue
        L = min(ln[t], RUN-1); g = grp[t]; G0 = run_g[base[t], L]*fg[t]; L0 = run_l[base[t], L]*fl[t]; c = chg[t]
        for k in range(K):
            G = G0*st_g[k, g]; S = L0*st_l[k, g]; z = min(1.0, .9/(G+S)); G *= z; S *= z
            v = np.log(1-G-S) if c == 0 else (np.log(G) + sz_g[g, c-1] if c > 0 else np.log(S) + sz_l[g, -c-1])
            r = min(.5, st_s[k]*fs[t]*ln[t]); v += np.log(1-r) if sub[t] == 0 else np.log(r) + called[dim[t], (sub[t]-1) % 4]
            r = min(.5, st_f[k]*ff[t]*ln[t]); v += np.log(1-r) if forn[t] == 0 else np.log(r) + f2[forn[t]-1]
            ee[i, k] = v
        for x in range(b0[t], b0[t+1]):
            for k in range(K): eq[i, k] += lq[tag[x], d[t], pg[x], q[x], k]

@nb.njit(cache=True, fastmath=True)
def accumulate(a, b, b0, clean, d, tag, pg, q, gam, w, cq, base, ln, grp, fg, fl, fs, ff, chg, sub, forn, run_g, run_l, st_g, st_l, st_s, st_f, S, gk):
    """S holds hits and expected hits by state: [kind, 0 hit 1 expected, state, group]."""
    K = gam.shape[1]
    for t in range(a, b):
        i = t - a
        for k in range(K): gk[t, k] += w*gam[i, k]
        if not clean[t]: continue
        for x in range(b0[t], b0[t+1]):
            for k in range(K): cq[tag[x], d[t], pg[x], q[x], k] += w*gam[i, k]

class HMM:
    slope = False
    def __init__(s, C=1, K=10, moving=False, wide=False, D=1, prev=10, bases4=False, slope=False, name=''):
        s.slope = slope
        s.C, s.K, s.moving, s.wide, s.D, s.prev, s.bases4, s.name = C, K, moving, wide, D, prev, bases4, name
    def prepare(s, d):
        """Model inputs from raw data."""
        c = d['ctx'].astype(np.int64); base = d['base'].astype(np.int64)
        x = dict(d); x['b'] = base if s.bases4 else np.isin(base, (1, 2)).astype(np.int64)
        x['dim'] = c[:, 0]*4 + base
        five = ((c[:, 1]*4 + c[:, 0])*4 + base)*16 + c[:, 3]*4 + c[:, 4]
        lg = np.minimum(d['len'], 3) - 1
        x['c5'] = five*3 + lg; x['c7'] = ((c[:, 2]*4 + c[:, 5])*1024 + five)*3 + lg
        x['qi'] = s.qi[np.minimum(d['q'], 93)]; x['pg'] = np.minimum(d['pq']//s.prev, 93//s.prev).astype(np.int64); x['pg'][d['b0'][d['ends'][:-1]]] = 93//s.prev
        s.P = 93//s.prev + 1
        if s.slope:
            q = d['q'].astype(int); a = d['pq'].astype(int); b = np.r_[93, 93, q[:-2]]; m = np.digitize(a - b, (-7, -1, 2, 8)); x['pg'] = x['pg']*5 + m; s.P *= 5
        x['clean'] = d['clean'].copy()
        return x
    def factors(s, x):
        n = len(x['b']); one = np.ones(n)
        if s.wide: return [s.F[i][x['c7']] for i in range(4)] + [s.group_of[x['c7']]]
        return [one, one, s.F[2][x['dim']], one, np.zeros(n, np.int64)]
    def fit(s, d, iters=14, log=print):
        used = np.unique(np.minimum(d['q'], 93)); s.alpha = used; s.qi = np.zeros(94, np.int64); s.qi[used] = range(len(used))
        # nearest known quality for values absent from training
        for v in range(94): s.qi[v] = np.abs(used.astype(int) - v).argmin()
        x = s.prepare(d); n = len(x['b']); R = len(x['ends'])-1; K, C = s.K, s.C; ok = x['clean']
        NC = 1024*16*3
        gain, loss, sub, forn = [(v & ok).astype(float) for v in (x['chg'] > 0, x['chg'] < 0, x['sub'] > 0, x['forn'] > 0)]; s.ev = (gain, loss, sub, forn)
        cs = np.concatenate([[0], np.cumsum(d['q'], dtype=np.int64)]); rq = np.array([(cs[x['b0'][b]] - cs[x['b0'][a]])/max(1, x['b0'][b]-x['b0'][a]) for a, b in zip(x['ends'][:-1], x['ends'][1:])])
        rid = np.repeat(np.arange(R), np.diff(x['ends']))
        s.group_of = np.zeros(NC, np.int64)
        if s.D > 1:   # difficulty of a context: mean quality of correct bases relative to their read
            fb = x['b0'][:-1]; use = ok & (x['nb'] > 0) & (x['chg'] == 0) & (x['sub'] == 0); r = d['q'][np.minimum(fb, len(d['q'])-1)].astype(float) - rq[rid]
            def m(key, size, prior, w): N = np.bincount(key[use], minlength=size); return (np.bincount(key[use], r[use], minlength=size) + w*prior)/(N+w), N
            p5, _ = m(x['c5'], 3072, r[use].mean(), 20); v, N = m(x['c7'], NC, p5[np.arange(NC) % 3072], 40)
            o = np.argsort(v); cum = np.cumsum(N[o])/max(1, N.sum()); s.group_of[o] = np.minimum((cum*s.D).astype(int), s.D-1)
        s.F = [np.ones(NC) for _ in range(4)] if s.wide else [None, None, np.ones(16), None]
        # start: states by local mean quality, classes by read mean quality
        if s.moving:
            w = np.repeat((cs[x['b0'][np.minimum(np.arange(0, n, 40)+40, n)]] - cs[x['b0'][np.arange(0, n, 40)]])/np.maximum(1, x['b0'][np.minimum(np.arange(0, n, 40)+40, n)] - x['b0'][np.arange(0, n, 40)]), 40)[:n]
        else: w = rq[rid]
        shares = (np.arange(1, K)/K)**1.5 if K != 10 else np.array([.02,.05,.1,.18,.28,.4,.55,.7,.85])
        z = np.searchsorted(np.quantile(w, shares), w); G = np.full((n, K), .02/K); G[np.arange(n), z] += .98; G /= G.sum(1, keepdims=True)
        rc = np.searchsorted(np.quantile(rq, (np.arange(1, C)/C)**1.3), rq) if C > 1 else np.zeros(R, int)
        s.pi = np.bincount(rc, minlength=C)/R; s.T = np.empty((C, K, K)); s.init = np.empty((C, K))
        for c in range(C):
            v = np.bincount(z[rc[rid] == c], minlength=K) + 5.0; s.init[c] = v/v.sum(); s.T[c] = .97*np.eye(K) + .03*s.init[c]
        if not s.moving: s.T[:] = np.eye(K)
        ng = 2 if not s.bases4 else 4; rr = lambda e: np.array([[max(1e-7, e[(x['b'] == b) & (x['len'] == l)].sum() + .5)/((ok & (x['b'] == b) & (x['len'] == l)).sum() + 500) for l in range(RUN)] for b in range(ng)])
        s.run = [rr(gain), rr(loss)]; s.sg = [np.ones((K, 5)), np.ones((K, 5))]; s.ss = np.full(K, sub.sum()/(x['len']*ok).sum()); s.sf = np.full(K, forn.sum()/(x['len']*ok).sum())
        s.sz = [np.log(np.array([[(gain if sg > 0 else loss)[(x['grp'] == g) & (x['chg']*sg == i+1)].sum() + 1/(i+1)**2 for i in range(MAXC)] for g in range(5)])) for sg in (1, -1)]
        s.sz = [v - np.log(np.exp(v).sum(1, keepdims=True)) for v in s.sz]
        s.f2 = np.log(np.bincount(x['forn'][forn > 0], minlength=3)[1:]/max(1, forn.sum()) + 1e-3)
        cd = np.full((16, 4), 1.0); m = sub > 0; np.add.at(cd, (x['dim'][m], (x['sub'][m]-1) % 4), 1); cd[np.arange(16), np.arange(16) % 4] = 1e-9; s.called = np.log(cd/cd.sum(1, keepdims=True))
        nq = len(used); shape = (32, s.D, s.P, nq, K)
        cq = np.zeros(shape); first_counts(x['b0'], ok, s.group_of[x['c7']] if s.wide else np.zeros(n, np.int64), x['tag'], x['pg'], x['qi'], G, cq); s.mstep(x, G, cq)
        last = -1e99
        for it in range(iters):
            G, cq, xi, i0, cp, ll = s.estep(x)
            s.mstep(x, G, cq)
            s.pi = (cp + .5)/(cp.sum() + .5*C)
            if s.moving: s.T = (xi + .01)/(xi + .01).sum(2, keepdims=True); s.init = (i0 + .1)/(i0 + .1).sum(1, keepdims=True)
            else: s.init = (G[x['ends'][:-1]].sum(0) + .5)[None]/(R + .5*K)
            log(f'  {s.name} iteration {it} {ll/len(x["qi"]):.5f}', flush=True)
            if ll - last < 2e-5*len(x['qi']): break
            last = ll
        return s
    def mstep(s, x, G, cq):
        ok = x['clean']; K = s.K
        # state effects and context effects, updated in turn
        for _ in range(2):
            fg, fl, fs, ff, _d = s.factors(x); L = np.minimum(x['len'], RUN-1)
            for i, f in ((0, fg), (1, fl)):
                base = s.run[i][x['b'], L]*f*ok
                for g in range(5):
                    m = x['grp'] == g; hit = s.ev[i][m] @ G[m]; fit = base[m] @ G[m]; s.sg[i][:, g] = (hit + 1)/(fit + 1)
                e = base*(s.sg[i][:, x['grp']].T*G).sum(1); key = x['b']*RUN + L; a = np.bincount(key, s.ev[i], minlength=len(s.run[i])*RUN); b = np.bincount(key, e, minlength=len(s.run[i])*RUN)
                s.run[i] = s.run[i]*((a + 3)/(b + 3)).reshape(s.run[i].shape); s.run[i] = np.clip(s.run[i], 1e-8, .8)
                if s.wide: s.context(i, x, s.ev[i], e*((a + 3)/(b + 3))[key]/f)
            for i, f, name in ((2, fs, 'ss'), (3, ff, 'sf')):
                b = (x['len']*f*ok).astype(float); v = (s.ev[i] @ G + 1)/(b @ G + 1/max(1e-9, s.ev[i].sum()/b.sum())); setattr(s, name, v)
                e = x['len']*ok*(G @ v)
                if s.wide: s.context(i, x, s.ev[i], e)
                elif i == 2: s.F[2] = (np.bincount(x['dim'], s.ev[2], minlength=16) + 5)/(np.bincount(x['dim'], e, minlength=16) + 5)
        # quality: sparse rows borrow from all states, then from the tag
        t = cq.sum((1, 2, 4)); t = (t + 5*t.sum(0)/t.sum())/(t.sum(1, keepdims=True) + 5)
        p = cq.sum((1, 4)); p = (p + 5*t[:, None])/(p.sum(2, keepdims=True) + 5)
        pk = cq.sum(1); pk = (pk + 15*p[..., None])/(pk.sum(2, keepdims=True) + 15)
        s.lq = np.log((cq + 15*pk[:, None])/(cq.sum(3, keepdims=True) + 15) + 1e-9)
    def context(s, i, x, hit, exp):
        a5, b5 = np.bincount(x['c5'], hit, minlength=3072), np.bincount(x['c5'], exp, minlength=3072); p = (a5 + 4)/(b5 + 4)
        a, b = np.bincount(x['c7'], hit, minlength=49152), np.bincount(x['c7'], exp, minlength=49152); p = p[np.arange(49152) % 3072]; s.F[i] = (a + 8*p)/(b + 8)
    def args(s, x):
        fg, fl, fs, ff, d = s.factors(x)
        return (x['b0'], x['clean'], x['b'], x['len'], x['grp'], x['chg'], x['sub'], x['forn'], fg, fl, fs, ff, d, x['tag'], x['pg'], x['qi'], *s.run, *s.sg, *s.sz, s.ss, s.sf, s.f2, s.called, x['dim'], s.lq)
    def estep(s, x):
        return estep(x['ends'], *s.args(x), s.T, s.init, s.pi, nb.get_num_threads())
    def score(s, d):
        """Held-out log likelihood per read base: errors, qualities, total."""
        x = s.prepare(d); r = held(x['ends'], *s.args(x), s.T, s.init, s.pi); return r/len(x['qi'])
    def __getstate__(s): return {k: v for k, v in s.__dict__.items() if k != 'ev'}
    def size(s): return sum(v.size for v in (*s.run, *s.sg, s.ss, s.sf, s.lq, s.T)) + sum(f.size for f in s.F if f is not None)

@nb.njit(cache=True)
def first_counts(b0, clean, d, tag, pg, q, G, cq):
    for t in range(len(b0)-1):
        if clean[t]:
            for x in range(b0[t], b0[t+1]): cq[tag[x], d[t], pg[x], q[x]] += G[t]

@nb.njit(cache=True, parallel=True, fastmath=True)
def estep(ends, b0, clean, base, ln, grp, chg, sub, forn, fg, fl, fs, ff, d, tag, pg, q, rg, rl, sg, sl, zg, zl, ss, sf, f2, called, dim, lq, T, init, pi, nt):
    C, K = init.shape; R = len(ends)-1; G = np.zeros((ends[-1], K)); cqs = np.zeros((nt,) + lq.shape); xis = np.zeros((nt, C, K, K)); i0 = np.zeros((nt, C, K)); cp = np.zeros((nt, C)); lls = np.zeros(nt)
    for th in nb.prange(nt):
        for r in range(th, R, nt):
            a, b = ends[r], ends[r+1]; n = b-a; ee = np.empty((n, K)); eq = np.empty((n, K))
            emissions(a, b, b0, clean, base, ln, grp, chg, sub, forn, fg, fl, fs, ff, d, tag, pg, q, rg, rl, sg, sl, zg, zl, ss, sf, f2, called, dim, lq, ee, eq)
            ee += eq; gs = np.empty((C, n, K)); x = np.zeros((C, K, K)); l = np.empty(C)
            for c in range(C): l[c] = np.log(pi[c]) + posterior(ee, T[c], init[c], gs[c], x[c])
            m = l.max(); w = np.exp(l-m); s = w.sum(); w /= s; lls[th] += m + np.log(s)
            for c in range(C):
                cp[th, c] += w[c]
                if w[c] < 1e-6: continue
                xis[th, c] += w[c]*x[c]; i0[th, c] += w[c]*gs[c, 0]
                for t in range(n):
                    for k in range(K): G[a+t, k] += w[c]*gs[c, t, k]
            for t in range(a, b):
                if clean[t]:
                    for y in range(b0[t], b0[t+1]):
                        for k in range(K): cqs[th, tag[y], d[t], pg[y], q[y], k] += G[t, k]
    return G, cqs.sum(0), xis.sum(0), i0.sum(0), cp.sum(0), lls.sum()

@nb.njit(cache=True, parallel=True, fastmath=True)
def held(ends, b0, clean, base, ln, grp, chg, sub, forn, fg, fl, fs, ff, d, tag, pg, q, rg, rl, sg, sl, zg, zl, ss, sf, f2, called, dim, lq, T, init, pi):
    """Class weights are updated along the read, so both parts are sums of one-step predictions."""
    C, K = init.shape; R = len(ends)-1; out = np.zeros((R, 2))
    for r in nb.prange(R):
        a, b = ends[r], ends[r+1]; n = b-a; ee = np.empty((n, K)); eq = np.empty((n, K))
        emissions(a, b, b0, clean, base, ln, grp, chg, sub, forn, fg, fl, fs, ff, d, tag, pg, q, rg, rl, sg, sl, zg, zl, ss, sf, f2, called, dim, lq, ee, eq)
        if T[0, 0, 0] == 1.0:
            v = np.log(init[0]); o = 0.0
            for t in range(n):
                v = v + ee[t]; m = v.max(); x = m + np.log(np.exp(v - m).sum()); out[r, 0] += x - o
                v = v + eq[t]; m = v.max(); o = m + np.log(np.exp(v - m).sum()); out[r, 1] += o - x
            continue
        f = np.empty((C, K)); g = np.empty((C, K))
        for c in range(C): f[c] = pi[c]*init[c]
        for t in range(n):
            x = 0.0; m = eq[t].max(); y = 0.0
            for c in range(C):
                for j in range(K):
                    if t:
                        v = 0.0
                        for i in range(K): v += f[c, i]*T[c, i, j]
                    else: v = f[c, j]
                    g[c, j] = v*np.exp(ee[t, j]); x += g[c, j]
            for c in range(C):
                for j in range(K): g[c, j] = g[c, j]/x*np.exp(max(eq[t, j]-m, -500.0)); y += g[c, j]
            for c in range(C):
                for j in range(K): f[c, j] = g[c, j]/y
            out[r, 0] += np.log(x); out[r, 1] += np.log(y) + m
    s = np.array([out[:, 0].sum(), out[:, 1].sum(), out.sum()])
    return s
