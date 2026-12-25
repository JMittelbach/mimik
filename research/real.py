"""Export real long reads of a new profile and write the subsets for the classifier test. real.py PROFILE"""
import subprocess, sys, os
p = sys.argv[1]; r = f'data/train/{p}'
for s in ('train', 'valid'): subprocess.run([os.environ['EXPORT'], f'{r}/{s}.bam', f'{r}/ref.fa', f'{r}/truth.bin', f'data/research/{p}-{s}'], check=True)
subprocess.run([sys.executable, 'research/generate.py', p, '2.5e6', 'real', 'other'], check=True)
for s in ('train', 'valid'):
    for k in ('steps', 'bases', 'reads'): os.remove(f'data/research/{p}-{s}.{k}')
