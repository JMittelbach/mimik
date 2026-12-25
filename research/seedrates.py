"""Error rates of simulated reads over several seeds against the training and held-out reads. seedrates.py PROFILE COVERAGE SEEDS PROGRAM=MODEL..."""
import subprocess, sys, os, numpy as np, pysam
p, cov, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]); r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/rates-{os.getpid()}'
ref = pysam.FastaFile(f'{r}/ref.fa'); G = {c: np.frombuffer(ref.fetch(c).encode(), 'u1') for c in ref.references}; m = np.fromfile(f'{r}/truth.bin', 'u1'); at = np.cumsum([0]+[len(G[c]) for c in ref.references]); ok = {c: m[at[i]:at[i+1]] == 1 for i, c in enumerate(ref.references)}
def count(path):
    n = np.zeros(4); per = []
    for x in pysam.AlignmentFile(path):
        if x.flag & 0xf04 or x.mapping_quality < 20: continue
        g, k = G[x.reference_name], ok[x.reference_name]; s = np.frombuffer(x.query_sequence.encode(), 'u1'); i, q = 0, x.reference_start; e = np.zeros(4)
        for o, l in x.cigartuples:
            if o in (0, 7, 8): u = k[q:q+l]; e[0] += u.sum(); e[1] += ((s[i:i+l] != g[q:q+l]) & u).sum()
            elif o == 1 and k[min(q, len(k)-1)]: e[2] += l
            elif o == 2 and k[q]: e[3] += l
            if o in (0, 7, 8, 1, 4): i += l
            if o in (0, 7, 8, 2, 3): q += l
        n += e; per.append(e)
    per = np.array(per); rate = per[:, 1:].sum(1)/np.maximum(per[:, 0], 1); w = per[:, 0]; poor = rate > .03
    return [*(1e6*n[1:]/n[0]), 100*w[poor].sum()/w.sum(), 1e6*per[~poor, 1].sum()/w[~poor].sum()]
show = lambda name, x: print(f'{p} {name:28s} sub {x[0]:6.0f} ins {x[1]:6.0f} del {x[2]:6.0f} per Mb | bases in reads above 3% error {x[3]:4.1f}% | sub in the others {x[4]:6.0f}', flush=True)
for s in ('train', 'valid'): show('real '+s, count(f'{r}/{s}.bam'))
for a in sys.argv[4:]:
    exe, model = a.split('='); rows = []
    for seed in range(seeds):
        subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', f'{cov}x', '--output', T, '--seed', str(100+seed), '--threads', '2', '--overwrite', '--quiet'], check=True)
        subprocess.run(f"{b}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {T}.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {T}.bam && rm {T}.fastq.gz", shell=True, check=True); rows.append(count(f'{T}.bam')); os.remove(f'{T}.bam')
    rows = np.array(rows); show(os.path.basename(model)[len(p)+1:-6], rows.mean(0)); print('   sd over seeds', np.round(rows.std(0, ddof=1), 1), flush=True)
