"""Can a classifier tell simulated read pairs from real ones? pairs.py PROFILE LABEL, 0.5 is no better than guessing.
Uses qualities alone, then qualities with errors and clips. Pairs of the training runs give the real baseline."""
import sys, zlib, numpy as np, pysam
from sklearn.ensemble import HistGradientBoostingClassifier as GB; from sklearn.model_selection import cross_val_predict; from sklearn.metrics import roc_auc_score
p, label = sys.argv[1:3]; P = f'data/train/{p}/'; CAP = 12000; code = np.full(256, 4, np.uint8); code[[65, 67, 71, 84]] = range(4); ref = {}
for l in open(P+'ref.fa'):
    if l[0] == '>': k = l[1:].split()[0]; ref[k] = []
    else: ref[k].append(l.strip())
off, o = {}, 0
for k, v in ref.items(): off[k] = o; o += sum(map(len, v))
R = code[np.frombuffer(''.join(map(''.join, ref.values())).encode(), np.uint8)]; truth = np.fromfile(P+'truth.bin', np.uint8) == 1

def read(path, L=None):
    """A random sample of pairs: quality, state (0 right, 1 wrong, 2 unknown, 3 inserted, 4 clipped), template base, deletions."""
    wait, out, rng = {}, [], np.random.default_rng(1); total = pysam.AlignmentFile(path).count(until_eof=True); keep = min(1, 3.2*CAP/total)
    for r in pysam.AlignmentFile(path):
        n = r.query_length
        if r.flag & 0xf04 or r.mate_is_unmapped or r.is_reverse == r.mate_is_reverse or not 0 < abs(r.template_length) <= 3000 or r.mapping_quality < 30 or zlib.crc32(r.query_name.encode())/2**32 > keep: continue
        L = L or n
        if n < L: continue
        q = np.frombuffer(r.query_qualities, np.uint8).copy(); s = code[np.frombuffer(r.query_sequence.encode(), np.uint8)]; st = np.full(n, 2, np.uint8); t = s.copy(); i, a, dl = 0, r.reference_start+off[r.reference_name], 0
        for op, k in r.cigartuples:
            if op == 0: x = np.arange(a, a+k); st[i:i+k] = np.where(truth[x] & (s[i:i+k] < 4), s[i:i+k] != R[x], 2); t[i:i+k] = R[x]
            elif op in (1, 4): st[i:i+k] = 3 if op == 1 else 4
            elif op == 2 and truth[a:a+k].all(): dl += 1
            i += k*(op in (0, 1, 4)); a += k*(op in (0, 2))
        t[t > 3] = 0
        if r.is_reverse: q, st, t = q[::-1], st[::-1], (3-t)[::-1]
        me = (q[:L], st[:L], t[:L], dl); other = wait.pop(r.query_name, None)
        if other is None: wait[r.query_name] = me
        else: out.append((other, me) if r.is_read2 else (me, other))
    out = [out[i] for i in rng.permutation(len(out))[:CAP]]
    return [np.stack([np.stack([x[m][j] for m in (0, 1)]) for x in out]) for j in range(4)]

def features(d, hard):
    q, st, t, dl = d; q = q.astype(np.float32); c = np.zeros(t.shape, np.int64); o, e = [], []
    for k in range(6): c[..., k:] = c[..., k:]*4+t[..., :t.shape[2]-k]
    b = hard[c]
    for m in (0, 1):
        y = q[:, m]; z = y-y.mean(1, keepdims=True); v = (z*z).mean(1)+1e-3; w = st[:, m] == 1
        o += [y.mean(1), v**.5, y.min(1), *np.quantile(y, (.05, .25, .5), axis=1), *[(z[:, k:]*z[:, :-k]).mean(1)/v for k in (1, 2, 5, 10, 25)], (y < 15).sum(1), (np.abs(np.diff(y)) > 0).sum(1), (z*b[:, m]).sum(1)/np.maximum(1, b[:, m].sum(1)), *[y[:, a:a+5].mean(1) for a in (0, 5)], *[p.mean(1) for p in np.array_split(z, 6, 1)]]
        near = (w[:, 1:] & w[:, :-1]).sum(1); e += [w.sum(1), (st[:, m] == 3).sum(1), (st[:, m] == 4).sum(1), dl[:, m], near, (w*y).sum(1)/np.maximum(1, w.sum(1)), (w & (y >= 30)).sum(1), (w*np.arange(w.shape[1])).sum(1)/np.maximum(1, w.sum(1)), (w & b[:, m]).sum(1)]
    o += [np.array([np.corrcoef(a, b_)[0, 1] if a.std()*b_.std() > 0 else 0 for a, b_ in zip(q[:, 0], q[:, 1])])]
    return np.stack(o, 1), np.stack(e, 1)
def auc(a, b):
    X, y = np.concatenate([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))]; i = np.random.default_rng(2).permutation(len(y)); return roc_auc_score(y[i], cross_val_predict(GB(max_iter=150, random_state=1), X[i], y[i], cv=5, method='predict_proba')[:, 1])
if __name__ == '__main__':
    real = read(P+'valid.bam'); L = real[0].shape[2]; other = read(P+'train.bam', L); sim = read(f'data/research/{p}={label}.bam', L)
    q, _, t, _ = other; c = np.zeros(t.shape, np.int64)
    for k in range(6): c[..., k:] = c[..., k:]*4+t[..., :t.shape[2]-k]
    z = q-q.mean(2, keepdims=True); m = np.bincount(c.ravel(), z.ravel(), minlength=4096)/np.maximum(1, np.bincount(c.ravel(), minlength=4096)); hard = m < np.quantile(m, .1); base = features(real, hard)
    names = [f'{m}.{x}' for m in (1, 2) for x in 'mean sd min q05 q25 median ac1 ac2 ac5 ac10 ac25 low changes hard c0 c5 p1 p2 p3 p4 p5 p6'.split()]+['mates']; en = [f'{m}.{x}' for m in (1, 2) for x in 'sub ins clip del adjacent errorq highq place hardsub'.split()]
    for n, d in (('real2', other), (label, sim)):
        f = features(d, hard); w = d[1] == 1; k = d[1] < 2; s = [(names, f[0], base[0]), (en, f[1], base[1])]; top = [(nn, (a.mean(0)-b.mean(0))/(b.std(0)+1e-9)) for nn, a, b in s]
        print(f'{p} {n:9s} AUC qualities {auc(base[0], f[0]):.3f} errors {auc(base[1], f[1]):.3f} both {auc(np.hstack(base), np.hstack(f)):.3f} | sub/Mb {1e6*w.sum()/k.sum():.0f} (real {1e6*(real[1] == 1).sum()/(real[1] < 2).sum():.0f}) clipped {100*(d[1] == 4).mean():.2f}% (real {100*(real[1] == 4).mean():.2f}%) pairs {len(d[0])} | ' + ' | '.join(', '.join(f'{nn[i]} {x[i]:+.2f}' for i in np.argsort(-np.abs(x))[:5]) for nn, x in top), flush=True)
