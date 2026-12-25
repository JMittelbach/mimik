"""Places where several reads of one strand hold the same error, real against simulated at the same depth.
agree.py PROFILE MODEL PROGRAM [real split]    Counts per Mb of confident sequence, by kind and number of agreeing reads."""
import subprocess, sys, os, numpy as np, pysam
p, model, exe = sys.argv[1:4]; r = f'data/train/{p}'; b = '.pixi/envs/default/bin'; T = f'data/research/agree-{os.getpid()}'; ill = p.startswith(('hiseq', 'nova', 'next', 'miseq'))
ref = pysam.FastaFile(f'{r}/ref.fa'); G = {c: np.frombuffer(ref.fetch(c).encode(), 'u1') for c in ref.references}; m = np.fromfile(f'{r}/truth.bin', 'u1'); at = np.cumsum([0]+[len(G[c]) for c in ref.references]); ok = {c: m[at[i]:at[i+1]] == 1 for i, c in enumerate(ref.references)}
def count(path, want=None):
    K = {'sub': [], 'del': [], 'ins': []}; depth = {c: np.zeros((2, len(G[c])+1)) for c in G}; bases = 0; err = dict.fromkeys(K, 0)
    for x in pysam.AlignmentFile(path):
        if x.flag & 0xf04 or x.mapping_quality < 20: continue
        c = x.reference_name; s = np.frombuffer(x.query_sequence.encode(), 'u1'); i, q = 0, x.reference_start; o = x.is_reverse
        if want and rng.random() > want: continue
        depth[c][int(o), q] += 1; depth[c][int(o), x.reference_end] -= 1
        for k, n in x.cigartuples:
            if k in (0, 7, 8):
                d = np.nonzero((s[i:i+n] != G[c][q:q+n]) & ok[c][q:q+n])[0]; K['sub'] += [(c, q+int(v), o, int(s[i+v])) for v in d]; bases += int(ok[c][q:q+n].sum())
            elif k == 2 and ok[c][q-1] and ok[c][min(q+n, len(ok[c])-1)]: K['del'].append((c, q, o, n))
            elif k == 1 and ok[c][q-1] and ok[c][min(q, len(ok[c])-1)]: K['ins'].append((c, q, o, n))
            if k in (0, 7, 8, 1, 4): i += n
            if k in (0, 7, 8, 2, 3): q += n
    mb = sum(v.sum() for v in ok.values())/1e6; out = []
    for k, v in K.items():
        n = np.unique(np.array([hash(z) for z in v]), return_counts=True)[1]; out.append(f'{k} {1e6*len(v)/bases:6.0f}/Mb  >=2 {np.sum(n>=2)/mb:7.1f} >=3 {np.sum(n>=3)/mb:6.1f} >=5 {np.sum(n>=5)/mb:5.1f}')
    return bases/mb/1e6, ' | '.join(out)
rng = np.random.default_rng(1)
for split in (sys.argv[4:] or ['valid', 'train']):
    d, t = count(f'{r}/{split}.bam'); print(f'{p} real {split:5s} {d:5.1f}x {t}', flush=True)
    subprocess.run([exe, 'dna', '--reference', f'{r}/ref.fa', '--model', model, '--coverage', f'{d*1.02:.3f}x', '--output', T, '--seed', '5', '--threads', '2', '--overwrite', '--quiet'], check=True)
    f = f'{T}_R1.fastq.gz {T}_R2.fastq.gz' if ill else f'{T}.fastq.gz'
    subprocess.run(f"{b}/minimap2 -t 2 -ax {'sr' if ill else 'map-ont' if p.startswith('ont') else 'map-hifi'} {r}/ref.fa {f} 2>/dev/null | {b}/samtools view -b -F 2308 -o {T}.bam && rm {f}", shell=True, check=True)
    d, t = count(f'{T}.bam'); print(f'{p} {os.path.basename(model)[len(p)+1:-6] or "now":10s} {d:5.1f}x {t}', flush=True); os.remove(f'{T}.bam')
