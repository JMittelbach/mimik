"""Chance to miss a known heterozygous SNV at the same number of reads and of supporting reads, real against simulated."""
import json, sys, numpy as np, pysam, gzip
root = f'data/calling/{sys.argv[1]}'; calls = json.load(open(f'{root}/calls.json')); V = {}
for l in gzip.open(f'{root}/truth.vcf.gz', 'rt'):
    x = l.split('\t')
    if l[0] != '#' and len(x[3]) == len(x[4]) == 1 and x[9].split(':')[0].replace('|', '/') in ('0/1', '1/0'): V[f'{x[0]}:{x[1]}'] = (x[3], x[4])
bed = {}
for l in open(f'{root}/confident.bed'): c, a, b = l.split(); bed.setdefault(c, []).append((int(a), int(b)))
P = [p for p in V if any(a < int(p.split(':')[1]) <= b for a, b in bed[p.split(':')[0]])]; groups = {}
for n in calls:
    b = pysam.AlignmentFile(f'{root}/{n}/map.bam'); m = {c: set(calls[n][c]['missed']['snv']) for c in calls[n]}; rows = []
    cov = {c: np.array(b.count_coverage(c, quality_threshold=0)) for c in bed}
    for p in P: c, x = p.split(':'); v = cov[c][:, int(x)-1]; r, a = V[p]; rows.append((v['ACGT'.index(r)]+v['ACGT'.index(a)], v['ACGT'.index(a)], *(p in m[c] for c in m)))
    groups.setdefault(n.rsplit('-', 1)[0], []).append(np.array(rows, float))
print(len(P), 'places', 'callers', list(calls['real-a']))
for g, r in groups.items():
    r = np.concatenate(r); w = np.concatenate(groups['real']); out = []
    for k in (0, 1, 2, 3, 4, 5, 6, 8):
        s = (r[:, 1] == k) if k < 8 else r[:, 1] >= 8; out.append(f'{k}: {s.mean():.4f} {r[s, 2].mean() if s.any() else 0:.2f}/{r[s, 3].mean() if s.any() else 0:.2f}')
    print(f'{g:6s} depth {r[:,0].mean():.2f} sd {r[:,0].std():.2f} missed {r[:,2].mean():.4f} {r[:,3].mean():.4f} | supporting reads: share, missed by each caller |', ' | '.join(out))
