"""Coverage that differs from place to place for a reason: the covariance of two independent sets, relative to mean depth. Chance cannot contribute. uneven.py FOLDER"""
import sys, numpy as np, pysam
root = f'data/calling/{sys.argv[1]}'; ref = pysam.FastaFile(f'{root}/ref.fa'); ok = {}
for l in open(f'{root}/confident.bed'): c, a, b = l.split(); ok.setdefault(c, np.zeros(ref.get_reference_length(c), bool))[int(a):int(b)] = 1
def depth(n):
    out = {}
    for c in ok:
        d = np.zeros(len(ok[c])+1)
        for r in pysam.AlignmentFile(f'{root}/{n}/map.bam').fetch(c):
            if not r.flag & 0xf04 and r.mapping_quality >= 20: d[r.reference_start] += 1; d[r.reference_end] -= 1
        out[c] = np.cumsum(d)[:-1]
    return out
gc = {c: np.isin(np.frombuffer(ref.fetch(c).encode(), 'S1'), [b'G', b'C']) for c in ok}
for a, b in [('real-a', 'real-b'), ('mimik-11', 'mimik-23'), *[(f'{t}-11', f'{t}-23') for t in ('art', 'cycsim') if __import__('os').path.exists(f'{root}/{t}-11/map.bam')]]:
    A, B = depth(a), depth(b); out = []
    for w in (100, 300, 1000, 3000, 10000):
        x, y, g = [], [], []
        for c in ok:
            n = len(ok[c])//w*w; k = ok[c][:n].reshape(-1, w).mean(1) > .95; x.append(A[c][:n].reshape(-1, w).mean(1)[k]); y.append(B[c][:n].reshape(-1, w).mean(1)[k]); g.append(gc[c][:n].reshape(-1, w).mean(1)[k])
        x, y, g = map(np.concatenate, (x, y, g)); x, y = x/x.mean(), y/y.mean(); all_ = np.mean((x-1)*(y-1))
        bins = np.digitize(g, np.quantile(g, np.linspace(0, 1, 21)[1:-1])); mx, my = (np.array([v[bins == i].mean() for i in range(20)])[bins] for v in (x, y)); rest = np.mean((x-mx)*(y-my))
        out.append(f'{w}: {np.sqrt(max(all_, 0)):.3f} ({np.sqrt(max(rest, 0)):.3f})')
    print(f'{a[:-3] if a[-1] != "a" else "real":6s} unevenness by window, in brackets what GC does not explain |', ' | '.join(out), flush=True)
