"""Substitutions away from known variants by quality value, per million bases of that quality. subquality.py FOLDER"""
import sys, gzip, os, numpy as np, pysam
root = f'data/calling/{sys.argv[1]}'; ref = pysam.FastaFile(f'{root}/ref.fa'); G = {}; edges = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 94])
for c in ref.references: G[c] = np.frombuffer(ref.fetch(c).encode(), 'u1').copy()
ok = {c: np.zeros(len(g), bool) for c, g in G.items()}
for l in open(f'{root}/confident.bed'): c, a, b = l.split(); ok[c][int(a):int(b)] = 1
for l in gzip.open(f'{root}/truth.vcf.gz', 'rt'):
    if l[0] != '#': x = l.split('\t'); ok[x[0]][max(0, int(x[1])-6):int(x[1])+len(x[3])+5] = 0
for n in sys.argv[2:] or ['real-a', 'real-b', 'mimik-11', 'mimik-23']:
    if not os.path.exists(f'{root}/{n}/map.bam'): continue
    T, E, alone = np.zeros(94), np.zeros(94), 0
    for r in pysam.AlignmentFile(f'{root}/{n}/map.bam'):
        if r.flag & 0xf04 or r.mapping_quality < 20: continue
        s = np.frombuffer(r.query_sequence.encode(), 'u1'); q = np.array(r.query_qualities); g, k = G[r.reference_name], ok[r.reference_name]; i, p = 0, r.reference_start
        for o, m in r.cigartuples:
            if o in (0, 7, 8): u = k[p:p+m]; d = s[i:i+m] != g[p:p+m]; T += np.bincount(q[i:i+m][u], minlength=94); E += np.bincount(q[i:i+m][u & d], minlength=94)
            if o in (0, 7, 8, 1, 4): i += m
            if o in (0, 7, 8, 2, 3): p += m
    t, e = (np.array([v[a:b].sum() for a, b in zip(edges, edges[1:])]) for v in (T, E))
    print(f'{n:10s} {1e6*E.sum()/T.sum():6.0f} per Mb |', ' '.join(f'Q{a}: {1e6*y/max(x,1):.0f} ({y:.0f})' for a, x, y in zip(edges, t, e) if x), flush=True)
