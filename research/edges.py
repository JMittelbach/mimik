"""Errors by distance from the ends of simulated long reads. edges.py PROFILE BAM_OR_MODEL PROGRAM"""
import sys, os, subprocess, numpy as np, pysam
p, model, exe = sys.argv[1:4]; r = f'data/train/{p}'; T = f'data/research/ends-{os.getpid()}'
subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', '6x', '--output', T, '--seed', '9', '--threads', '2', '--overwrite', '--quiet'], check=True)
ref = pysam.FastaFile(f'{r}/ref.fa'); n = 0; W = [np.zeros(12), np.zeros(12)]; import re
turn = str.maketrans('ACGT', 'TGCA')
for x in pysam.FastxFile(f'{T}.fastq.gz'):
    m = re.search(r'ref=(\w+):(\d+)-(\d+) strand=([+-])', x.comment or '')
    if not m or ',' in x.comment: continue
    s = ref.fetch(m[1], int(m[2])-1, int(m[3])); s = s.translate(turn)[::-1] if m[4] == '-' else s; n += 1
    for k in range(12): W[0][k] += x.sequence[k] != s[k]; W[1][k] += x.sequence[-1-k] != s[-1-k]
print(p, os.path.basename(model), n, 'reads, share that differ from the origin by position from start', np.round(W[0]/n, 3), 'from end', np.round(W[1]/n, 3)); os.remove(f'{T}.fastq.gz')
