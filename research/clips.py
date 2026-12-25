"""What are clipped read ends made of? clips.py PROFILE. Shares are of all bases."""
import sys, numpy as np, pysam
from collections import Counter
p = sys.argv[1]; P = f'data/train/{p}/'; ref = {r.name: r.sequence for r in pysam.FastxFile(P+'ref.fa')}; T = str.maketrans('ACGTN', 'TGCAN')
for split in ('train', 'valid'):
    c, total, n = Counter(), 0, 0; w = []
    for r in pysam.AlignmentFile(P+split+'.bam'):
        if r.flag & 0xf04 or r.mapping_quality < 30: continue
        n += 1
        if n > 150000: break
        total += r.query_length
        for left in (True, False):
            op, k = r.cigartuples[0 if left else -1]
            if op != 4: continue
            five = left != r.is_reverse; s = r.query_sequence[:k] if left else r.query_sequence[-k:]; q = np.array(r.query_qualities[:k] if left else r.query_qualities[-k:]); g = ref[r.reference_name]; a = r.reference_start-k if left else r.reference_end
            t = g[max(0, a):a+k]; m = np.mean([x != y for x, y in zip(s, t)]) if len(t) == k else 1; paired = not r.mate_is_unmapped and r.is_reverse != r.mate_is_reverse
            kind = 'start' if five else 'adapter' if paired and 0 < abs(r.template_length) < r.query_length else ('low ' if q.mean() < 20 else 'good ')+('like' if m < .4 else 'half' if m < .65 else 'random')
            c[kind] += k; w.append((kind, k, q.mean(), m))
    print(split, {k: f'{100*v/total:.3f}%' for k, v in c.most_common()}); 
    for k in c: x = np.array([y[1:] for y in w if y[0] == k]); print('  ', k, len(x), 'median length %.0f, quality %.1f, wrong %.2f' % tuple(np.median(x, 0)))
