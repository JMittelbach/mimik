"""Data shared by the long-read model comparison. Every model sees exactly these reads."""
import numpy as np
from pathlib import Path

ST = np.dtype([('read','<u4'),('pos','<u4'),('len','<u2'),('chg','<i2'),('base','u1'),('sub','u1'),('forn','u1'),('clean','u1'),('nb','<u2'),('_','<u2')])
RD = np.dtype([(x,'<u4') for x in ('contig','start','rev','length','c1','c2','mapq','end')])
BS = np.dtype([(x,'u1') for x in ('q','role','call','off')])
EX = Path('data/research'); TRUNC = 6000; RUN = 25; MAXC = 3

def reference(profile):
    s = ''.join(l.strip() for l in open(f'data/train/{profile}/ref.fa') if l[0] != '>')
    code = np.zeros(256, np.uint8); code[[65,67,71,84]] = range(4)
    return code[np.frombuffer(s.encode(), np.uint8)]

def group(n): return np.select([n <= 1, n == 2, n <= 4, n <= 7], [0, 1, 2, 3], 4)

def context(R, st, rev, k=3):
    """Bases before and after each run in read orientation, nearest first."""
    p, n = st['pos'].astype(np.int64), st['len'].astype(np.int64); G = len(R); out = []
    for side in (0, 1):
        for j in range(1, k + 1):
            left = R[np.clip(p - j, 0, G-1)]; right = R[np.clip(p + n - 1 + j, 0, G-1)]
            out.append(np.where(rev, 3 - (right if side == 0 else left), left if side == 0 else right).astype(np.uint8))
    return np.stack(out, 1)

def load(prefix, R, budget, seed=5):
    """Random reads, each cut to one random stretch of TRUNC steps, until `budget` steps."""
    st, bs, rd = (np.memmap(f'{prefix}.{k}', t, 'r') for k, t in (('steps',ST),('bases',BS),('reads',RD)))
    n = np.bincount(st['read'], minlength=len(rd)); s0 = np.concatenate([[0], np.cumsum(n)]); b0 = np.concatenate([[0], np.cumsum(st['nb'], dtype=np.int64)])
    rng = np.random.default_rng(seed); keep = []; total = 0
    for r in rng.permutation(len(rd)):
        if n[r] < 200 or rd['mapq'][r] < 20: continue
        m = min(n[r], TRUNC); a = s0[r] + rng.integers(0, n[r] - m + 1); keep.append((a, a + m)); total += m
        if total >= budget: break
    si = np.concatenate([np.arange(a, b) for a, b in keep]); bi = np.concatenate([np.arange(b0[a], b0[b]) for a, b in keep])
    s, b = np.array(st[si]), np.array(bs[bi]); lens = np.array([b_ - a for a, b_ in keep]); ends = np.concatenate([[0], np.cumsum(lens)])
    rev = np.repeat(rd['rev'][s['read'][ends[:-1]]], lens) > 0
    d = dict(ends=ends, pos=s['pos'], rev=rev, len=np.minimum(s['len'], 60).astype(np.int64), base=s['base'], chg=np.clip(s['chg'], -MAXC, MAXC).astype(np.int64),
             sub=s['sub'], forn=np.minimum(s['forn'], 2), clean=s['clean'] > 0, nb=s['nb'].astype(np.int64), q=b['q'], role=b['role'], call=b['call'], off=b['off'])
    d['ctx'] = context(R, s, rev); d['b0'] = np.concatenate([[0], np.cumsum(d['nb'])])
    sid = np.repeat(np.arange(len(s)), d['nb']); g = group(d['len'])
    first = d['off'] == 0; last = np.zeros(len(b), bool); last[d['b0'][1:][d['nb'] > 0] - 1] = True
    # A vanished run leaves its mark on the next one.
    gone = np.zeros(len(s), bool); gone[1:] = d['nb'][:-1] == 0; gone[ends[:-1]] = False
    wrong = (d['chg'][sid] != 0) | (gone[sid] & first)
    d['tag'] = np.select([d['role'] == 1, d['role'] == 2], [30, 31], (g[sid]*3 + np.select([first, last], [0, 2], 1))*2 + wrong).astype(np.int64)
    pq = np.empty(len(b), np.uint8); pq[1:] = b['q'][:-1]; pq[d['b0'][ends[:-1]]] = 93
    d['pq'] = pq; d['grp'] = g
    return d
