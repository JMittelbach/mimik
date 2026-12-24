"""Train and time the Rust model on one profile. rust.py PROFILE [THREADS]"""
import subprocess, sys, os
p = sys.argv[1]; t = sys.argv[2] if len(sys.argv) > 2 else '2'; r = f'data/train/{p}'; os.makedirs('data/models', exist_ok=True)
subprocess.run(['/usr/bin/time', '-f', '%e s %M KiB', os.environ.get('MIMIK', 'target/release/mimik'), 'train', '--reference', f'{r}/masked.fa', '--bam', f'{r}/train.bam', '--output', f'data/models/{p}{os.environ.get('TAGGED', '')}.mimik', '--threads', t, '--platform', 'nanopore' if p.startswith('ont') else 'pacbio' if 'hifi' in p else 'illumina', '--overwrite'], check=True)
print(p, os.path.getsize(f'data/models/{p}{os.environ.get('TAGGED', '')}.mimik')/1e6, 'MB', flush=True)
