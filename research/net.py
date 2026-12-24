"""Small recurrent network over homopolymer steps: the neural alternative. net.py fit PROFILE STEPS EPOCHS"""
import sys, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
torch.set_num_threads(2); torch.manual_seed(1); W = 6; H = 96; B = 96; TT = 128; MAXB = 8

class Net(nn.Module):
    def __init__(s, nq):
        super().__init__(); s.nq = nq; s.site = nn.Sequential(nn.Linear(4*(2*W+1)+7, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU())
        s.gru = nn.GRU(48+12+16, H, batch_first=True); s.qe = nn.Embedding(nq+1, 16)
        s.err = nn.Sequential(nn.Linear(H+48, 64), nn.ReLU(), nn.Linear(64, 7+4+3)); s.qual = nn.Sequential(nn.Linear(H+48+16+6+3, 96), nn.ReLU(), nn.Linear(96, nq))
    def hidden(s, site, prev, pq, h=None):
        e = s.site(site); o, h = s.gru(torch.cat([e, prev, s.qe(pq)], -1), h); return torch.cat([o, e], -1), h

def inputs(d, R):
    """Site features, previous outcome, targets. Six bases each side of the run."""
    n = len(d['len']); c = context(R, dict(pos=d['pos'], len=d['len']), d['rev'], W); site = np.zeros((n, 4*(2*W+1)+7), np.float32)
    for j in range(2*W): site[np.arange(n), j*4 + c[:, j]] = 1
    site[np.arange(n), 8*W + d['base']] = 1; L = d['len']; k = 8*W+4
    for i, v in enumerate((L == 1, L == 2, L == 3, L == 4, L > 4, np.log(L), np.minimum(L, 25)/10)): site[:, k+i] = v
    first = np.zeros(n, bool); first[d['ends'][:-1]] = True
    out = np.zeros((n, 12), np.float32); out[np.arange(n), d['chg']+3] = 1; out[:, 7] = d['sub'] > 0; out[:, 8] = d['forn'] > 0; out[:, 9] = d['nb'] == 0
    prev = np.zeros_like(out); prev[1:] = out[:-1]; prev[first] = 0; prev[first, 10] = 1
    return site, prev

def batches(d, qi, rng):
    """Reads laid end to end in B streams. The state restarts at each read."""
    R = len(d['ends'])-1; order = rng.permutation(R) if rng else np.arange(R); L = np.diff(d['ends'])[order]; lanes = [[] for _ in range(B)]; tot = np.zeros(B, int)
    for r, l in zip(order, L): k = tot.argmin(); lanes[k].append(r); tot[k] += l
    idx = np.full((B, tot.max()), -1, np.int64)
    for k, rs in enumerate(lanes):
        if rs: v = np.concatenate([np.arange(d['ends'][r], d['ends'][r+1]) for r in rs]); idx[k, :len(v)] = v
    return idx

def run(net, d, qi, X, opt=None, rng=None, sched=None):
    site, prev = X; nq = net.nq; idx = batches(d, qi, rng); h = None; tot = np.zeros(2)
    b0 = d['b0']; q = qi[np.minimum(d['q'], 93)]; start = np.zeros(len(d['len']), bool); start[d['ends'][:-1]] = True
    pq = np.append(nq, q[:-1]); pq[b0[d['ends'][:-1]]] = nq; lastq = pq[np.minimum(b0[:-1], len(pq)-1)]
    for a in range(0, idx.shape[1], TT):
        I = idx[:, a:a+TT]; m = I >= 0; J = np.where(m, I, 0)
        # Reads restart where the previous outcome says so; the state itself is cut at block borders only.
        if h is not None: h = h.detach()*torch.from_numpy(~(start[J[:, 0]])).float()[None, :, None]
        z, h = net.hidden(torch.from_numpy(site[J]), torch.from_numpy(prev[J]), torch.from_numpy(lastq[J]), h)
        c = m & d['clean'][J]; t = J[c]
        if len(t) == 0: continue
        z = z[torch.from_numpy(c)]; o = net.err(z); L = (F.cross_entropy(o[:, :7], torch.from_numpy(d['chg'][t]+3), reduction='sum') + F.cross_entropy(o[:, 7:11], torch.from_numpy(np.where(d['sub'][t] > 0, (d['sub'][t].astype(np.int64)-1) % 4 + 0, d['base'][t].astype(np.int64))), reduction='sum')
            + F.cross_entropy(o[:, 11:], torch.from_numpy(d['forn'][t].astype(np.int64)), reduction='sum'))
        # A correct base is coded as its own letter, so the four outcomes are right or one of three wrong bases.
        n = d['nb'][t]; own = np.repeat(np.arange(len(t)), n); x = np.repeat(b0[t] - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())
        f = np.zeros((len(x), 9), np.float32); f[np.arange(len(x)), d['role'][x]] = 1; f[:, 3] = d['off'][x] == 0; f[:, 4] = np.minimum(d['off'][x], 10)/5; f[:, 5] = (d['nb'][t][own] - d['off'][x] == 1)
        f[np.arange(len(x)), 6 + np.sign(d['chg'][t][own]) + 1] = 1
        lq = F.cross_entropy(net.qual(torch.cat([z[torch.from_numpy(own)], net.qe(torch.from_numpy(pq[x])), torch.from_numpy(f)], -1)), torch.from_numpy(q[x]), reduction='sum')
        tot += L.item(), lq.item()
        if opt: opt.zero_grad(); ((L*3 + lq)/len(x)).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    return -tot/len(q)

if __name__ == '__main__':
    p, budget, epochs = sys.argv[2], int(float(sys.argv[3])), int(sys.argv[4]); R = reference(p); tr, va = load(EX/f'{p}-train', R, budget), load(EX/f'{p}-valid', R, 2500000)
    used = np.unique(np.minimum(tr['q'], 93)); qi = np.array([np.abs(used.astype(int)-v).argmin() for v in range(94)]); net = Net(len(used)); X = inputs(tr, R); rng = np.random.default_rng(1); t = time.time()
    steps = epochs*(len(tr['len'])//(B*TT) + 25); opt = torch.optim.Adam(net.parameters(), 3e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps*2, pct_start=.1)
    V = inputs(va, R)
    for e in range(epochs):
        a = run(net, tr, qi, X, opt, rng, sched)
        with torch.no_grad(): b = run(net, va, qi, V)
        print(f'{p} net epoch {e} train {a.sum():.5f} valid errors {b[0]:.5f} qualities {b[1]:.5f} total {b.sum():.5f}, numbers {sum(x.numel() for x in net.parameters())/1e6:.2f}M, {time.time()-t:.0f} s', flush=True)
        torch.save(dict(state=net.state_dict(), used=used, qi=qi), EX/f'{p}-net.pt')
