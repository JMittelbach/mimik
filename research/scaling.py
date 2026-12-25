"""One run of the scaling test: train on one BAM, then score three flow cells no run has seen. scaling.py LABEL BAM MEMORY MILLION_RUNS ROUNDS SEED"""
import os, re, subprocess, sys, time
label, bam, memory, size, rounds, seed = sys.argv[1:]; r = 'data/train/ont-cells'; cells = ('PAW88001', 'PAY12990', 'PBA20413'); platform = 'nanopore'; cuts = 'cuts'
if os.path.exists(f'data/train/{bam}'): r, platform, cuts, cells, bam = f'data/train/{bam}', 'pacbio' if 'hifi' in bam else 'nanopore', f'cuts-{bam}', ('valid',), 'train'   # a whole profile
exe = os.environ['VARIANTS'] + f'/h{memory}'
env = dict(os.environ, MIMIK_SAMPLE=str(float(size)*1e6), MIMIK_ROUNDS=rounds, MIMIK_SEED=seed, MIMIK_LOSS='1', MIMIK_CUTS=f'data/research/{cuts}.json', MIMIK_HELD=','.join(f'{r}/{c}.bam' for c in cells))
t = time.time(); p = subprocess.run(['/usr/bin/time', '-f', '%M KiB', exe, 'train', '--reference', f'{r}/masked.fa', '--bam', f'{r}/{bam}.bam', '--output', f'data/models/ont-{label}.mimik', '--threads', '2', '--platform', platform, '--overwrite'], env=env, capture_output=True, text=True)
open(f'data/research/scaling-{label}.log', 'w').write(p.stderr); assert p.returncode == 0, p.stderr[-2000:]
held = re.findall(r'held (\S+) runs \d+ errors (\S+) qualities (\S+) total (\S+)', p.stderr)
print(f'{label:12s} {bam:9s} memory {memory:3s} runs {size:>3s}M rounds {rounds:2s} seed {seed} | ' + ' | '.join(f'{c} {e} {q} {a}' for c, e, q, a in held) + f' | {time.time()-t:.0f} s {int(re.findall(r"(\d+) KiB", p.stderr)[-1])//1024} MiB', flush=True)
