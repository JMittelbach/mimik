"""Splits wrong calls into wrong genotypes at known variants and calls where nothing is known, and compares depth and allele balance at known heterozygous places. genotypes.py FOLDER"""
import json, sys, numpy as np, pysam, gzip
root = f'data/calling/{sys.argv[1]}'; calls = json.load(open(f'{root}/calls.json')); truth = {}
for l in gzip.open(f'{root}/truth.vcf.gz', 'rt'):
    if l[0] != '#': x = l.split('\t'); truth[f'{x[0]}:{x[1]}'] = (x[3], x[4], x[9].split(':')[0].replace('|', '/'))
bed = [l.split() for l in open(f'{root}/confident.bed')]; ok = {}
for c, a, b in bed: ok.setdefault(c, []).append((int(a), int(b)))
inside = lambda p: any(a < int(p.split(':')[1]) <= b for a, b in ok[p.split(':')[0]])
het = [p for p, (r, a, g) in truth.items() if len(r) == len(a) == 1 and g in ('0/1', '1/0') and inside(p)]; het = [het[i] for i in np.random.default_rng(2).permutation(len(het))[:2500]]
def balance(name):
    b = pysam.AlignmentFile(f'{root}/{name}/map.bam'); d, a = [], []; cov = {c: np.array(b.count_coverage(c, quality_threshold=0)) for c in ok}
    for p in het:
        c, x = p.split(':'); x = int(x)-1; n = cov[c][:, x]; r, al, _ = truth[p]; k = n['ACGT'.index(al)]; t = k+n['ACGT'.index(r)]; d.append(t); a.append(k)
    d, a = np.array(d), np.array(a); s = d >= 6; e = (a[s]/d[s]-.5)**2; return f'known het: depth {d.mean():.1f} sd {d.std():.2f} below 6x {np.mean(d<6):.3f} | alt share {(a.sum()/d.sum()):.3f} spread over chance {np.mean(e/(0.25/d[s])):.2f}'
S = {}
for n, x in calls.items():
    out = []
    for c in x:
        for t in ('snv', 'indel'):
            f, m = set(x[c]['false'][t]), set(x[c]['missed'][t]); out.append(f'{c} {t}: false new {len(f-set(truth))} genotype {len(f&set(truth))} | missed whole {len(m-f)} genotype {len(m&f)}'); S[n, c, t] = f-set(truth)
    print(n, balance(n)); [print('   ', o) for o in out]
for c in ('bcftools', 'clair3'):
    for t in ('snv', 'indel'):
        a, b = S['real-a', c, t], S['real-b', c, t]; print(c, t, 'new false calls in both real halves', len(a & b), 'of', len(a), len(b), '| with either caller', len((S['real-a','bcftools',t]|S['real-a','clair3',t]) & (S['real-b','bcftools',t]|S['real-b','clair3',t])))
