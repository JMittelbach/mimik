"""Read ends that collapse: clipped tails, real against simulated. tails.py PROFILE PROGRAM MODEL"""
import subprocess, sys, os, numpy as np, pysam
p, exe, model = sys.argv[1:4]; r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/tails-{os.getpid()}'
subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', '4x', '--output', T, '--seed', '3', '--threads', '1', '--overwrite', '--quiet'], check=True)
subprocess.run(f"{b}/minimap2 -t 1 -ax sr {r}/ref.fa {T}_R1.fastq.gz {T}_R2.fastq.gz 2>/dev/null | {b}/samtools view -b -F 2308 -o {T}.bam; rm {T}_R?.fastq.gz", shell=True, check=True)
ref = pysam.FastaFile(f'{r}/ref.fa'); G = {c: np.frombuffer(ref.fetch(c).encode(), 'u1') for c in ref.references}
for name, path in (('held-out', f'{r}/valid.bam'), ('training', f'{r}/train.bam'), ('simulated', f'{T}.bam')):
    n = clip = adapt = head = 0; tail = []; W = np.zeros(9); D = np.zeros(9); Q = np.zeros(9); full = []
    for x in pysam.AlignmentFile(path):
        if x.is_unmapped or x.flag & 0x900 or x.is_duplicate: continue
        n += 1
        if n > 150000: break
        L = x.query_length; c = x.cigartuples; end = c[0] if x.is_reverse else c[-1]; start = c[-1] if x.is_reverse else c[0]
        if start[0] == 4: head += start[1]
        if end[0] != 4: continue
        k = end[1]; short = 0 < abs(x.template_length) < L; clip += k; adapt += k*short
        if short or k < 10: continue
        tail.append(k); s = np.frombuffer(x.query_sequence.encode(), 'u1'); q = np.array(x.query_qualities); g = G[x.reference_name]
        if x.is_reverse: a = x.reference_start-k; S_, R_, q_ = s[:k][::-1], g[max(a, 0):x.reference_start][::-1], q[:k][::-1]
        else: S_, R_, q_ = s[-k:], g[x.reference_end:x.reference_end+k], q[-k:]
        m = min(len(R_), k)
        i = np.minimum((np.arange(m)*9)//k, 8); np.add.at(W, i, S_[:m] != R_[:m]); np.add.at(D, i, 1); np.add.at(Q, i, q_[:m]); full.append((S_[:m] != R_[:m]).mean())
    t = np.array(tail); f = np.array(full); n = min(n, 150000)
    print(f'{p} {name:9s} clipped end {100*clip/n/L:.2f}% of bases, adapter {100*adapt/n/L:.2f}%, clipped start {100*head/n/L:.2f}% | tails of 10+ without adapter in {100*len(t)/n:.2f}% of reads, length {np.round(np.quantile(t, (.1,.25,.5,.75,.9)))}, mismatch share {np.round(np.quantile(f, (.1,.25,.5,.75,.9)), 2)}')
    print('    mismatch along the tail', np.round(W/D, 2), 'quality', np.round(Q/D, 1), flush=True)
os.remove(f'{T}.bam')
