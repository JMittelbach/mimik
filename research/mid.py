"""Unevenness of molecule midpoints in training data, by scale. Two random halves of the molecules, only what they share counts."""
import sys, numpy as np, pysam, zlib
for p in sys.argv[1:]:
    b = pysam.AlignmentFile(f'data/train/{p}/train.bam'); M = {}
    for r in b:
        if r.flag & 0xf04 or r.mapping_quality < 20: continue
        if r.is_paired:
            if r.template_length <= 0 or r.template_length > 2000 or r.is_reverse == r.mate_is_reverse: continue
            m = r.reference_start+r.template_length//2
        else: m = (r.reference_start+r.reference_end)//2
        M.setdefault(r.reference_name, []).append((m, zlib.crc32(r.query_name.encode()) >> 5 & 1))
    out = []
    for w in (100, 300, 1000, 3000, 10000):
        X = []
        for c, v in M.items():
            v = np.array(v); n = b.get_reference_length(c)//10000*10000
            if n < 50000 or len(v) < 200: continue
            big = np.bincount(v[v[:, 0] < n, 0]//10000, minlength=n//10000); good = (big > .3*np.median(big[big > 0])) & (big < 3*np.median(big[big > 0])); good[1:-1] &= good[:-2] & good[2:]
            k = n//w; H = np.stack([np.bincount(u, minlength=k)[:k] for u in (v[(v[:, 1] == h) & (v[:, 0] < k*w), 0]//w for h in (0, 1))], 1); X.append(H[good[np.minimum(np.arange(k)*w//10000, len(good)-1)]])
        X = np.concatenate(X).astype(float); X /= X.mean(0); z = (X[:, 0]-1)*(X[:, 1]-1); out.append(f'{w}: {np.sign(z.mean())*abs(z.mean())**.5:.3f} +- {z.std()/len(z)**.5/2/max(abs(z.mean())**.5, .01):.3f}')
    print(p, sum(map(len, M.values())), 'molecules |', ' | '.join(out), flush=True)
