"""Read quality by read length in training reads. length.py PROFILE"""
import sys, numpy as np, pysam
for p in sys.argv[1:]:
    L, Q, A = [], [], []
    for r in pysam.AlignmentFile(f'data/train/{p}/train.bam'):
        if r.flag & 0xf04 or r.mapping_quality < 20: continue
        q = np.frombuffer(r.query_qualities, np.uint8); L.append(len(q)); Q.append(q.mean()); A.append(r.query_alignment_length/len(q))
    L, Q, A = map(np.array, (L, Q, A)); e = np.quantile(L, np.linspace(0, 1, 9)); g = np.clip(np.searchsorted(e, L, 'right')-1, 0, 7); n = 1+0*L
    print(p, f'mean quality by read {Q.mean():.2f}, by base {(Q*L).sum()/L.sum():.2f} | by length group', *[f'{int(np.median(L[g == i]))}:{Q[g == i].mean():.1f}(sd {Q[g == i].std():.1f}, aligned {A[g == i].mean():.2f})' for i in range(8)])
