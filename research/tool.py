"""Train the tool, simulate from its training windows and compare with held-out real reads. tool.py PROFILE LABEL [skip]"""
import subprocess, sys, os; os.environ["MIMIK_LOSS"] = "1"
import sys; from common import EX
p, label = sys.argv[1:3]; v = [a for a in sys.argv[3:] if a != 'skip']; exe = 'target/release/mimik'
if v: exe = f'{v[0]}/target/release/mimik'; os.environ.update(MIMIK=exe, TAGGED='-' + label)
import shutil; own = str(EX/f'mimik-{p}-{label}'); shutil.copy(exe, own); exe = own; os.environ['MIMIK'] = exe   # a rebuild must not change a running test
tag = os.environ.get('TAGGED', ''); r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; f = EX/f'{p}={label}'
def go(c): subprocess.run(c, shell=True, check=True)
if 'skip' not in sys.argv: go(f'{sys.executable} research/rust.py {p}')
if p.startswith(('hiseq', 'novaseq', 'nextseq', 'miseq')):
    go(f'{exe} dna --reference {r}/ref.fa --model data/models/{p}{tag}.mimik --coverage 10x --output {f} --seed 5 --threads 2 --overwrite')
    go(f"{b}/minimap2 -t 2 -ax sr {r}/ref.fa {f}_R1.fastq.gz {f}_R2.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {f}.bam && rm {f}_R[12].fastq.gz")
    go(f'{sys.executable} research/pairs.py {p} {label}'); os.remove(f'{f}.bam'); os.remove(own); sys.exit()
go(f'{exe} dna --reference {r}/ref.fa --model data/models/{p}{tag}.mimik --coverage 4x --output {f} --seed 5 --threads 2 --overwrite')
go(f"{b}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {f}.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {f}.bam && {os.environ['EXPORT']} {f}.bam {r}/ref.fa {r}/truth.bin {f} && rm {f}.bam {f}.fastq.gz")
go(f'{sys.executable} research/tell.py {p} {label}')
os.remove(own)
