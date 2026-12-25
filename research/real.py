"""Export real long reads of a new profile and write the subsets for the classifier test. real.py PROFILE"""
import subprocess, sys, os, pysam
p = sys.argv[1]; r = f'data/train/{p}'
for s in ('train', 'valid'):
    out = f'data/research/{p}-{s}'
    with pysam.AlignmentFile(f'{r}/{s}.bam') as f: share = 70e6 / sum(x.query_length for x in f if not x.flag & 0x900)
    subprocess.run(['.pixi/envs/default/bin/samtools', 'view', '-b', *(['-s', f'{7 + share:.4f}'] if share < 1 else []), '-o', f'{out}.bam', f'{r}/{s}.bam'], check=True)   # the exporter holds all reads in memory
    subprocess.run([os.environ['EXPORT'], f'{out}.bam', f'{r}/ref.fa', f'{r}/truth.bin', out], check=True); os.remove(f'{out}.bam')
subprocess.run([sys.executable, 'research/generate.py', p, '2.5e6', 'real', 'other'], check=True)
for s in ('train', 'valid'):
    for k in ('steps', 'bases', 'reads'): os.remove(f'data/research/{p}-{s}.{k}')
