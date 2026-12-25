"""Speed and memory by genome size and threads for every trained platform. scale.py GENOME... (FASTA files)

Settings by environment: MIMIK (program), PLATFORMS (names of models), THREADS, BASES, all lists separated by spaces."""
import os, re, subprocess, sys, time
from pathlib import Path
E = os.environ.get
models = [m for m in E('PLATFORMS', 'hiseq-2500 novaseq-6000 novaseq-x nextseq-2000 miseq sequel2-hifi sequel2-hifi-20kb revio-hifi ont-r10-sup ont-r10-hac').split() if Path(f'data/models/{m}.mimik').exists()]
BASES, THREADS, PROGRAM = float(E('BASES', 60e6)), [int(t) for t in E('THREADS', '1 2').split()], E('MIMIK', 'target/release/mimik')
print('| Platform | Genome | Threads | Start (s) | Mb/s | Peak memory (MiB) |\n|---|---:|---:|---:|---:|---:|')
for g in sys.argv[1:]:
    size = sum(len(l) - 1 for l in open(g, 'rb') if l[:1] != b'>')
    def run(m, bases, t):
        out = f'data/scale-{os.getpid()}'
        begin = time.time()
        r = subprocess.run(['/usr/bin/time', '-f', '%M', PROGRAM, 'dna', '--reference', g, '--model', f'data/models/{m}.mimik', '--coverage', f'{bases/size:.8f}', '--seed', '1', '--threads', str(t), '--output', out, '--overwrite', '--quiet'], capture_output=True, text=True)
        took = time.time() - begin
        for f in Path('data').glob(f'scale-{os.getpid()}*'): f.unlink()
        if r.returncode: raise SystemExit(r.stderr)
        return took, int(r.stderr.split()[-1]) / 1024
    for m in models:
        for t in THREADS:
            start, _ = run(m, 3e5, t); full, memory = run(m, BASES, t)
            print(f'| {m} | {size/1e6:.0f} Mb | {t} | {start:.1f} | {(BASES-3e5)/1e6/(full-start):.2f} | {memory:.0f} |', flush=True)
