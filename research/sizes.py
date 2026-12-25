"""Insertions and deletions by size, per Mb of real and simulated long reads. sizes.py PROFILE PROGRAM MODEL"""
import subprocess, sys, os, numpy as np, pysam
p, exe, model = sys.argv[1:4]; r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/sizes-{os.getpid()}'
subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', '40x', '--output', T, '--seed', '4', '--threads', '2', '--overwrite', '--quiet'], check=True)
subprocess.run(f"{b}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {T}.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {T}.bam; rm {T}.fastq.gz", shell=True, check=True)
ref = pysam.FastaFile(f'{r}/ref.fa'); m = np.fromfile(f'{r}/truth.bin', 'u1'); at = np.cumsum([0]+[ref.get_reference_length(c) for c in ref.references]); ok = {c: m[at[i]:at[i+1]] == 1 for i, c in enumerate(ref.references)}
E = [1, 2, 3, 5, 10, 20, 50, 1 << 30]; print(p, 'sizes', E[:-1], ': events per Mb, then share of all inserted or deleted bases by size')
for name, path in (('real', f'{r}/train.bam'), ('valid', f'{r}/valid.bam'), ('simulated', f'{T}.bam')):
    n = 0; H = {1: np.zeros(7), 2: np.zeros(7)}; B = {1: np.zeros(7), 2: np.zeros(7)}
    for x in pysam.AlignmentFile(path):
        if x.flag & 0xf04 or x.mapping_quality < 20: continue
        k = ok[x.reference_name]; z = x.reference_start
        for o, c in x.cigartuples:
            if o in (0, 7, 8): n += k[z:z+c].sum()
            elif o in (1, 2) and k[z-1:z+1+(c if o == 2 else 0)].all(): j = np.digitize(c, E)-1; H[o][j] += 1; B[o][j] += c
            if o in (0, 2, 3, 7, 8): z += c
    print(f'{name:9s}', ' '.join(f'{t} ' + ' '.join(f'{v:.1f}' for v in 1e6*H[o]/n) + f' | bases {1e6*B[o].sum()/n:.0f}: ' + ' '.join(f'{v:.0f}' for v in 1e6*B[o]/n) for o, t in ((1, 'ins'), (2, 'del'))), flush=True)
os.remove(f'{T}.bam')
