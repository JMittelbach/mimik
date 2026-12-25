"""How many reads of one strand share a wrong base, over places away from known variants. repeats.py CALLING_FOLDER SET..."""
import sys, numpy as np, pysam
import os; Q0 = int(os.environ.get("MINQ", 15)); root = sys.argv[1]; ref = pysam.FastaFile(f'{root}/ref.fa'); code = np.full(256, 4, 'u1'); code[list(b'ACGT')] = range(4)
ok = {c: np.zeros(ref.get_reference_length(c), bool) for c in ref.references}
for l in open(f'{root}/confident.bed'): c, a, b = l.split()[:3]; ok[c][int(a):int(b)] = True
for l in open(f'{root}/truth.vcf'):
    if l[0] != '#': c, p, _, r = l.split()[:4]; ok[c][max(0, int(p)-12):int(p)+len(r)+10] = False
for name in sys.argv[2:]:
    H = np.zeros(9); H2 = np.zeros(9); n = w = 0; tri = np.zeros((9, 2)); 
    for c in ref.references:
        g = code[np.frombuffer(ref.fetch(c).encode(), 'u1')]; L = len(g); C = np.zeros((2, 4, L), 'u2')
        for x in pysam.AlignmentFile(f'{root}/{name}/map.bam').fetch(c):
            if x.flag & 0xf04 or x.mapping_quality < 30: continue
            s = code[np.frombuffer(x.query_sequence.encode(), 'u1')]; q = np.array(x.query_qualities); i, z = 0, x.reference_start
            for o, k in x.cigartuples:
                if o in (0, 7, 8): u = np.nonzero((s[i:i+k] < 4) & (q[i:i+k] >= Q0))[0]; C[int(x.is_reverse), s[i:i+k][u], z+u] += 1
                if o in (0, 7, 8, 1, 4): i += k
                if o in (0, 7, 8, 2, 3): z += k
        at = np.nonzero(ok[c] & (g < 4))[0]; D = C.sum(1)[:, at]; C[:, g[at], at] = 0; K = C[:, :, at].max(1); H += np.bincount(np.minimum(K.ravel(), 8), minlength=9); n += D.sum(); w += C[:, :, at].sum(); both = np.minimum(C[0][:, at], C[1][:, at]).max(0); H2 += np.bincount(np.minimum(both, 8), minlength=9)
    mb = sum(v.sum() for v in ok.values())/1e6
    print(f'{name:9s} depth {n/mb/1e6:.1f} wrong {1e6*w/n:.0f}/Mb | places per Mb where 2..7, 8+ reads of a strand share a wrong base', ' '.join(f'{v/mb:.1f}' for v in H[2:]), '| where 1.. of each strand share it', ' '.join(f'{v/mb:.1f}' for v in H2[1:6]), flush=True)
