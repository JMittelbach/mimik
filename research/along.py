"""Error rate and mean quality by distance from the start of long reads. along.py PROFILE PROGRAM MODEL"""
import subprocess, sys, os, numpy as np, pysam
p, exe, model = sys.argv[1:4]; r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/along-{os.getpid()}'
subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', '40x', '--output', T, '--seed', '4', '--threads', '2', '--overwrite', '--quiet'], check=True)
subprocess.run(f"{b}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {T}.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {T}.bam; rm {T}.fastq.gz", shell=True, check=True)
ref = pysam.FastaFile(f'{r}/ref.fa'); G = {c: np.frombuffer(ref.fetch(c).encode(), 'u1') for c in ref.references}; m = np.fromfile(f'{r}/truth.bin', 'u1'); at = np.cumsum([0]+[len(G[c]) for c in ref.references]); ok = {c: m[at[i]:at[i+1]] == 1 for i, c in enumerate(ref.references)}
E = np.array([0, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 1 << 30])
for name, path in (('real', f'{r}/train.bam'), ('simulated', f'{T}.bam')):
    n, e, q, l = (np.zeros(9) for _ in range(4)); w = np.zeros(8); we = np.zeros(8); wq = np.zeros(8); L = np.array([0, 5000, 10000, 15000, 20000, 30000, 50000, 80000, 1 << 30])
    for x in pysam.AlignmentFile(path):
        if x.flag & 0xf04 or x.mapping_quality < 20: continue
        g, k = G[x.reference_name], ok[x.reference_name]; s = np.frombuffer(x.query_sequence.encode(), 'u1'); Q = np.array(x.query_qualities); i, z = 0, x.reference_start; a = b_ = 0
        for o, c in x.cigartuples:
            if o in (0, 7, 8):
                u = k[z:z+c]; d = (s[i:i+c] != g[z:z+c]) & u; pos = np.arange(i, i+c); pos = len(s)-1-pos if x.is_reverse else pos; j = np.digitize(pos, E)-1; n += np.bincount(j, u, 9); e += np.bincount(j, d, 9); q += np.bincount(j, Q[i:i+c]*u, 9); a += u.sum(); b_ += d.sum()
            if o in (0, 7, 8, 1, 4): i += c
            if o in (0, 7, 8, 2, 3): z += c
        j = np.digitize(len(s), L)-1; w[j] += a; we[j] += b_; wq[j] += Q.mean()*a
    print(p, name, 'by position', ' '.join(f'{E[i]}: {1e6*e[i]/n[i]:.0f} (Q{q[i]/n[i]:.1f})' for i in range(9) if n[i])); print('      by read length, share of bases and rate', ' '.join(f'{L[i]}: {100*w[i]/w.sum():.1f}% {1e6*we[i]/w[i]:.0f} (Q{wq[i]/w[i]:.1f})' for i in range(8) if w[i]), flush=True)
os.remove(f'{T}.bam')
