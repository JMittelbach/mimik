"""Train on simulated reads and see whether the trainer finds the spread they were written with. selftest.py PROFILE MODEL WRITER TRAINER"""
import subprocess, sys, os
p, model, writer, trainer = sys.argv[1:5]; r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/self-{os.getpid()}'; go = lambda c: subprocess.run(c, shell=True, check=True)
go(f'{writer} dna --reference {r}/ref.fa --model {model} --coverage {sys.argv[5]}x --output {T} --seed 7 --threads 2 --overwrite --quiet')
go(f"{b}/minimap2 -t 2 -ax {'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {T}.fastq.gz 2>/dev/null | {b}/samtools sort -m 512M -o {T}.bam && {b}/samtools index {T}.bam && rm {T}.fastq.gz")
go(f"MIMIK_LOSS=1 {trainer} train --reference {r}/masked.fa --bam {T}.bam --output {T}.mimik --threads 2 --platform {'nanopore' if p.startswith('ont') else 'pacbio'} --overwrite --quiet; rm {T}.*")
