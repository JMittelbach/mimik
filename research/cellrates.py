"""Error rates of each real flow cell on the shared windows. Bases in confident sequence away from known variants."""
import pysam, numpy as np, sys
r = 'data/train/ont-cells'; ref = {x.name: x.sequence for x in pysam.FastxFile(f'{r}/masked.fa')}
for c in sys.argv[1:] or ('PAW87816', 'PAW88001', 'PAY87794', 'PAY87954', 'PAY77227', 'PBA16846', 'PAY12990', 'PBA20413', 'five'):
    M = np.zeros(4); q = np.zeros(94); H = np.zeros((12, 2)); hiq = np.zeros(2); ident = []
    for x in pysam.AlignmentFile(f'{r}/{c}.bam'):
        if x.flag & 0x904 or x.mapping_quality < 20: continue
        s = ref[x.reference_name]; seq = x.query_sequence; ql = x.query_qualities; i, p = 0, x.reference_start; m0 = M.copy()
        a, b = np.frombuffer(seq.encode(), 'S1'), np.frombuffer(s.encode(), 'S1'); Q = np.asarray(ql)
        for op, n in x.cigartuples:
            if op in (0, 7, 8):
                k = b[p:p+n] != b'N'; e = (a[i:i+n] != b[p:p+n]) & k; M[0] += k.sum(); M[1] += e.sum(); h = (Q[i:i+n] >= 40) & k; hiq += [h.sum(), (h & e).sum()]
            elif op == 1 and s[p] != 'N': M[2] += n
            elif op == 2: M[3] += (b[p:p+n] != b'N').sum()
            i += n*(op in (0, 1, 4, 7, 8)); p += n*(op in (0, 2, 3, 7, 8))
        d = M-m0; ident.append((d[1:].sum()/max(d[0], 1), Q.mean()))
    ident = np.array(ident); print(f'{c:9s} sub {1e6*M[1]/M[0]:.0f} ins {1e6*M[2]/M[0]:.0f} del {1e6*M[3]/M[0]:.0f} per Mb | reads: median error {1e6*np.median(ident[:,0]):.0f} | mean q {ident[:,1].mean():.1f} | Q40+ share {hiq[0]/M[0]:.3f} wrong {1e6*hiq[1]/hiq[0]:.0f}/Mb', flush=True)
