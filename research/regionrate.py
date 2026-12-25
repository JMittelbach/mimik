"""Are the HG002 test regions harder? The same flow cells, HG005 and HG003 only, on the test regions and on the training windows."""
import sys, json, numpy as np, pysam; sys.path.insert(0, 'benchmark')
from collections import defaultdict; from metrics import mask_region; from regions import DATA
d = 'data/research/region'; reg = {c: json.load(open(f'data/real/test-{c}.json')) for c in ('chr7', 'chr13', 'chr15')}; start = dict(chr7=86605000, chr13=27696000, chr15=89757000)
for cell, sample in (('PAW87816', 'HG005'), ('PAY87954', 'HG003')):
    iv, var = defaultdict(list), defaultdict(list)
    for l in open(DATA/f'{sample}-benchmark.bed'): c, a, b = l.split()[:3]; iv[c].append((int(a), int(b)))
    for l in open(f'{d}/{sample}.vcf'):
        if l[0] != '#': c, p, _, ref = l.split()[:4]; var[c].append((int(p)-1, ref))
    T = np.zeros(4); per = []
    for c in reg:
        s = np.frombuffer(reg[c]['dna'].upper().encode(), 'S1'); ok = np.array(mask_region(reg[c]['dna'], start[c], iv[c], var[c])) == 1; M = np.zeros(4)
        for x in pysam.AlignmentFile(f'{d}/{cell}.bam'):
            if x.reference_name != c: continue
            a = np.frombuffer(x.query_sequence.encode(), 'S1'); i, p = 0, x.reference_start-start[c]
            for op, n in x.cigartuples:
                if op in (0, 7, 8):
                    lo, hi = max(p, 0), min(p+n, len(s))
                    if hi > lo: k = ok[lo:hi]; e = (a[i+lo-p:i+hi-p] != s[lo:hi]) & k; M[0] += k.sum(); M[1] += e.sum()
                elif op == 1 and 0 <= p < len(s) and ok[p]: M[2] += n
                elif op == 2: M[3] += ok[max(p, 0):max(0, min(p+n, len(s)))].sum()
                i += n*(op in (0, 1, 4, 7, 8)); p += n*(op in (0, 2, 3, 7, 8))
        T += M; per.append(f'{c} {1e6*M[1]/M[0]:.0f}')
    print(cell, sample, 'test regions: sub %.0f ins %.0f del %.0f per Mb |' % tuple(1e6*T[1:]/T[0]), ', '.join(per), flush=True)
