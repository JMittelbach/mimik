"""One small recurrent network for every platform. Each tick (a cycle, or a homopolymer run) sums table lookups,
updates H numbers of memory and then draws errors and qualities. The overall quality level of the read is given.
tick.py PROFILE H EPOCHS LABEL        profile hiseq-2500 uses the exported pairs"""
import sys, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
torch.set_num_threads(2); LEVELS = 32; TT = 128; M = 64; I = 48

def tag(role, ln, off, n, wrong):
    first = 2*np.select([ln <= 8, ln <= 10, ln <= 13], [np.maximum(ln, 1)-1, 8, 9], 10)+wrong
    later = 22+(np.select([ln <= 4, ln <= 7], [0, 1], 2)*3+np.where(off+1 >= n, 2, (off > 2).astype(int)))*2+wrong
    return np.select([role == 1, role == 2, off == 0], [40, 41, first], later)
def tri(a, b, c): return (a.astype(np.int64)*4+b)*4+c

class Net(nn.Module):
    """sizes: entries of each tick table; qual: entries of each table read by the quality head."""
    def __init__(s, sizes, qual, nq, H, errors):
        super().__init__(); s.off = np.cumsum([0]+sizes[:-1]); s.qoff = np.cumsum([0]+qual[:-1]) if qual else None; s.nq = nq; s.errors = errors
        s.emb = nn.EmbeddingBag(sum(sizes), I, mode='sum'); nn.init.normal_(s.emb.weight, 0, .3); s.gru = nn.GRU(I, H, batch_first=True)
        s.a = nn.Linear(H, M); s.skip = nn.EmbeddingBag(sum(sizes), M, mode='sum'); nn.init.normal_(s.skip.weight, 0, .1); s.b = nn.Linear(M, nq)
        if qual: s.qe = nn.EmbeddingBag(sum(qual), M, mode='sum'); nn.init.normal_(s.qe.weight, 0, .3)
        if errors: s.e = nn.Linear(H, M); s.eskip = nn.EmbeddingBag(sum(sizes), M, mode='sum'); nn.init.normal_(s.eskip.weight, 0, .1); s.eb = nn.Linear(M, 14)
    def tick(s, f, h=None):
        B, T, K = f.shape; x = (f+torch.from_numpy(s.off)).reshape(-1, K); o, h = s.gru(s.emb(x).view(B, T, I), h); return o, x.view(B, T, K), h
    def quality(s, o, x, q=None):
        z = s.a(o)+s.skip(x)
        if q is not None: z = z+s.qe(q+torch.from_numpy(s.qoff))
        return s.b(F.relu(z))
    def error(s, o, x): return s.eb(F.relu(s.e(o)+s.eskip(x)))

# ---------------------------------------------------------------- long reads
class Long:
    errors = True
    def __init__(s, tr):
        s.used = np.unique(np.minimum(tr['q'], 93)); s.nq = len(s.used); s.qi = np.array([np.abs(s.used.astype(int)-v).argmin() for v in range(94)]); l = s.mean(tr); s.cut = np.quantile(l, np.arange(1, LEVELS)/LEVELS); s.lev = np.searchsorted(s.cut, l)
        s.sizes = [64, 64, 64, 64, 64, 100, 29, s.nq+1, LEVELS]; s.qual = [42, s.nq+1]
    def mean(s, d): c = np.r_[0, np.cumsum(d['q'], dtype=np.int64)]; a, b = d['b0'][d['ends'][:-1]], d['b0'][d['ends'][1:]]; return (c[b]-c[a])/np.maximum(1, b-a)
    def static(s, d, R):
        c = context(R, dict(pos=d['pos'], len=d['len']), d['rev'], 6); return np.stack([tri(c[:, 2], c[:, 1], c[:, 0]), tri(c[:, 5], c[:, 4], c[:, 3]), tri(c[:, 6], c[:, 7], c[:, 8]), tri(c[:, 9], c[:, 10], c[:, 11]), tri(c[:, 0], d['base'], c[:, 6]), d['base'].astype(np.int64)*25+np.minimum(d['len'], 24)], 1)
    def tables(s, d, R):
        n = len(d['len']); st = d['ends'][:-1]; first = np.zeros(n, bool); first[st] = True; lev = np.repeat(np.searchsorted(s.cut, s.mean(d)), np.diff(d['ends']))
        o = (d['chg']+3)*4+(d['sub'] > 0)*2+(d['forn'] > 0); p = np.r_[28, o[:-1]]; p[first] = 28; q = s.qi[np.minimum(d['q'], 93)]; pq = np.r_[s.nq, q[:-1]]; pq[d['b0'][st]] = s.nq; lq = pq[np.minimum(d['b0'][:-1], len(pq)-1)]
        sid = np.repeat(np.arange(n), d['nb']); gone = np.zeros(n, bool); gone[1:] = d['nb'][:-1] == 0; gone[first] = False; wrong = (d['chg'][sid] != 0) | (gone[sid] & (d['off'] == 0)); d['tick'] = np.concatenate([s.static(d, R), np.stack([p, lq, lev], 1)], 1).astype(np.int64)
        d['qt'] = np.stack([tag(d['role'], d['len'][sid], d['off'].astype(int), d['nb'][sid], wrong), pq], 1).astype(np.int64); d['qy'] = q.astype(np.int64)
        d['ey'] = np.stack([d['chg']+3, np.where(d['sub'] > 0, (d['sub'].astype(np.int64)-1) % 4, d['base']), d['forn']], 1).astype(np.int64); return d
    def losses(s, net, d, J, m, h):
        o, x, h = net.tick(torch.from_numpy(d['tick'][J]), h); c = m & d['clean'][J]; t = J[c]; k = torch.from_numpy(c); o, x = o[k], x[k]; e = net.error(o, x); y = torch.from_numpy(d['ey'][t]); L = sum(F.cross_entropy(e[:, a:b], y[:, i], reduction='sum') for i, (a, b) in enumerate(((0, 7), (7, 11), (11, 14))))
        n = d['nb'][t]; own = np.repeat(np.arange(len(t)), n); b = np.repeat(d['b0'][t]-np.r_[0, np.cumsum(n)[:-1]], n)+np.arange(n.sum()); own = torch.from_numpy(own); return L, F.cross_entropy(net.quality(o[own], x[own], torch.from_numpy(d['qt'][b])), torch.from_numpy(d['qy'][b]), reduction='sum'), len(b), h

def lanes(ends, B, rng):
    R = len(ends)-1; order = rng.permutation(R) if rng else np.arange(R); L = np.diff(ends)[order]; lane = [[] for _ in range(B)]; tot = np.zeros(B, int)
    for r, l in zip(order, L): k = tot.argmin(); lane[k].append(r); tot[k] += l
    idx = np.full((B, tot.max()), -1, np.int64)
    for k, rs in enumerate(lane):
        if rs: v = np.concatenate([np.arange(ends[r], ends[r+1]) for r in rs]); idx[k, :len(v)] = v
    return idx

def fit(sp, tr, va, H, epochs, log, B=96):
    torch.manual_seed(1); net = Net(sp.sizes, sp.qual, sp.nq, H, sp.errors); rng = np.random.default_rng(1); steps = epochs*(len(tr['tick'])//(B*TT)+30); opt = torch.optim.Adam(net.parameters(), 4e-3); sc = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, total_steps=2*steps, pct_start=.05); done = 0; t0 = time.time()
    for ep in range(epochs):
        for d, train in ((tr, True), (va, False)):
            idx = lanes(d['ends'], B, rng if train else None); h = None; tot = np.zeros(2); torch.set_grad_enabled(train)
            for a in range(0, idx.shape[1], TT):
                Ix = idx[:, a:a+TT]; m = Ix >= 0; L, Q, n, h = sp.losses(net, d, np.where(m, Ix, 0), m, h); h = h.detach(); tot += float(L), float(Q)
                if train and n:
                    for g in opt.param_groups: g['lr'] = 8e-3*min(1, done/60+.05)*max(.02, .5*(1+np.cos(np.pi*min(1, done/steps))))
                    opt.zero_grad(); ((3*L+Q)/n).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); done += 1
        r = -tot/len(va['q']); log(f'epoch {ep} valid errors {r[0]:.5f} qualities {r[1]:.5f} total {r.sum():.5f}, numbers {sum(p.numel() for p in net.parameters())/1e6:.3f}M, {time.time()-t0:.0f} s')
    torch.set_grad_enabled(False); return net

def write_long(sp, net, d, R, seed):
    torch.manual_seed(seed); g = np.random.default_rng(seed); st = sp.static(d, R); n = np.diff(d['ends']); order = np.argsort(-n); start = d['ends'][:-1][order]; n = n[order]; Mx = len(n); lev = g.choice(sp.lev, Mx); out = [([], []) for _ in range(Mx)]; p = np.full(Mx, 28); lq = np.full(Mx, sp.nq); gone = np.zeros(Mx, bool); h = None; base, ln = d['base'].astype(int), d['len']
    draw = lambda z: torch.multinomial(F.softmax(z, -1), 1)[:, 0].numpy()
    for t in range(n.max()):
        A = int((n > t).sum()); i = start[:A]+t; f = np.concatenate([st[i], np.stack([p[:A], lq[:A], lev[:A]], 1)], 1).astype(np.int64); o, x, h = net.tick(torch.from_numpy(f[:, None]), None if h is None else h[:, :A].contiguous()); o, x = o[:, 0], x[:, 0]; e = net.error(o, x); chg = draw(e[:, :7])-3; s = draw(e[:, 7:11]); fo = draw(e[:, 11:]); b = base[i]; m = np.maximum(0, ln[i]+chg); tot = m+fo
        wrong = (s != b) & (m > 0); at = (g.random(A)*np.maximum(1, m)).astype(int); calls = np.repeat(b[:, None], max(1, tot.max()), 1); k = np.where(wrong)[0]; calls[k, at[k]] = s[k]; qs = np.zeros_like(calls); lq = lq[:A].copy()
        for j in range(tot.max()):
            a = np.where(tot > j)[0]; role = np.where(j >= m[a], 2, np.where(wrong[a] & (at[a] == j), 1, 0)); tg = tag(role, ln[i][a], np.full(len(a), j), tot[a], ((chg[a] != 0) | (gone[:A][a] & (j == 0))).astype(int)); q = draw(net.quality(o[a], x[a], torch.from_numpy(np.stack([tg, lq[a]], 1).astype(np.int64)))); lq[a] = q; qs[a, j] = sp.used[q]; z = role == 2; calls[a[z], j] = g.integers(0, 4, z.sum())
        for a in range(A): out[order[a]][0].append(calls[a, :tot[a]]); out[order[a]][1].append(qs[a, :tot[a]])
        p = (chg+3)*4+wrong*2+(fo > 0); gone = tot == 0
    c, q = [np.concatenate(o[0]) for o in out], [np.concatenate(o[1]) for o in out]; return np.concatenate(c).astype(np.uint8), np.concatenate(q).astype(np.uint8), np.cumsum([len(v) for v in c])

# ---------------------------------------------------------------- Illumina, one tick per cycle
class Short:
    errors = False; qual = []
    def __init__(s, x):
        s.used = np.unique(x['q']); s.nq = len(s.used); s.qi = np.array([np.abs(s.used.astype(int)-v).argmin() for v in range(94)]); m = x['q'].mean(2); s.cut = [np.quantile(m[:, k], np.arange(1, LEVELS)/LEVELS) for k in (0, 1)]; s.lev = s.level(x['q']); s.L = x['q'].shape[2]; s.sizes = [64]*5+[2*s.L, s.nq+1, s.nq+1, 2*LEVELS]
    def level(s, q): m = q.mean(2); return np.stack([np.searchsorted(s.cut[k], m[:, k]) for k in (0, 1)], 1)
    def static(s, x):
        r = np.pad(x['ref'], ((0, 0), (0, 0), (9, 6))); a = lambda k: r[:, :, 9+k:9+k+s.L]; mate = np.arange(2)[None, :, None]; return [tri(a(-2), a(-1), a(0)), tri(a(-5), a(-4), a(-3)), tri(a(-8), a(-7), a(-6)), tri(a(1), a(2), a(3)), tri(a(-1), a(0), a(1)), np.broadcast_to(mate*s.L+np.arange(s.L), x['ref'].shape)]
    def tables(s, x):
        q = s.qi[x['q']].astype(np.int64); N = len(q); st = np.full((N, 2, 1), s.nq); lv = s.level(x['q'])[:, :, None]+np.array([0, LEVELS])[None, :, None]; f = s.static(x)+[np.concatenate([st, q[:, :, :-1]], 2), np.concatenate([st, st, q[:, :, :-2]], 2), np.broadcast_to(lv, q.shape)]
        x['tick'] = np.stack(f, 3).reshape(N*2, s.L, len(f)).astype(np.int16); x['qy'] = q.reshape(N*2, s.L); return x
def fit_short(sp, tr, va, H, epochs, log, B=192):
    torch.manual_seed(1); net = Net(sp.sizes, [], sp.nq, H, False); rng = np.random.default_rng(1); n = len(tr['tick']); steps = epochs*(n//B); opt = torch.optim.Adam(net.parameters(), 4e-3); done = 0; t0 = time.time()
    def loss(d, i): o, x, _ = net.tick(torch.from_numpy(d['tick'][i].astype(np.int64))); return F.cross_entropy(net.quality(o.reshape(-1, o.shape[2]), x.view(-1, x.shape[2])).view(-1, sp.nq), torch.from_numpy(d['qy'][i].reshape(-1)))
    for ep in range(epochs):
        o = rng.permutation(n); torch.set_grad_enabled(True)
        for k in range(n//B):
            for g in opt.param_groups: g['lr'] = 8e-3*min(1, done/60+.05)*max(.02, .5*(1+np.cos(np.pi*done/steps)))
            opt.zero_grad(); l = loss(tr, o[k*B:k*B+B]); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); done += 1
        torch.set_grad_enabled(False); r = np.mean([loss(va, np.arange(k, min(k+400, len(va['tick'])))).item() for k in range(0, len(va['tick'])-399, 400)]); log(f'epoch {ep} qualities {-r:.5f}, numbers {sum(p.numel() for p in net.parameters())/1e6:.3f}M, {time.time()-t0:.0f} s')
    return net
def write_short(sp, net, x, seed):
    torch.manual_seed(seed); g = np.random.default_rng(seed); N = len(x['q']); lev = sp.lev[g.integers(0, len(sp.lev), N)]; st = np.stack(sp.static(x), 3); out = np.empty(x['q'].shape, np.uint8)
    for m in (0, 1):
        a = b = np.full(N, sp.nq); h = None
        for t in range(sp.L): f = np.concatenate([st[:, m, t], np.stack([a, b, lev[:, m]+m*LEVELS], 1)], 1).astype(np.int64); o, z, h = net.tick(torch.from_numpy(f[:, None]), h); q = torch.multinomial(F.softmax(net.quality(o[:, 0], z[:, 0]), 1), 1)[:, 0].numpy(); a, b = q, a; out[:, m, t] = sp.used[q]
    return out

if __name__ == '__main__':
    p, H, epochs, label = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; log = lambda s: print(p, label, s, flush=True)
    if p == 'hiseq-2500':
        import short; tr, va = short.load('train', 40000), short.load('valid', 12000); sp = Short(tr); net = fit_short(sp, sp.tables(tr), sp.tables(va), H, epochs, log); torch.save((sp, net.state_dict(), H), EX/f'{p}-{label}.pt'); short.tell(va, tr, {label: (write_short(sp, net, va, 3), va)})
    else:
        from generate import write; R = reference(p); tr, va = load(EX/f'{p}-train', R, 5e6), load(EX/f'{p}-valid', R, 2.5e6); sp = Long(tr); net = fit(sp, sp.tables(tr, R), sp.tables(va, R), H, epochs, log); torch.save((sp, net.state_dict(), H), EX/f'{p}-{label}.pt')
        gen = load(EX/f'{p}-valid', R, 2.5e6, seed=11); t = time.time(); c, q, stop = write_long(sp, net, gen, R, 1); log(f'wrote {len(q)/1e6:.1f} Mb at {len(q)/1e6/(time.time()-t):.2f} Mb/s'); write(p, label, c, q, stop)
        import subprocess; subprocess.run([sys.executable, 'research/tell.py', p, label])
