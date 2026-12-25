"""What do reads show at false SNVs away from known variants? falsehifi.py FOLDER CALLER"""
import json, sys, gzip, numpy as np, pysam
root, caller = f'data/calling/{sys.argv[1]}', sys.argv[2]; calls = json.load(open(f'{root}/calls.json')); truth = {':'.join(l.split('\t')[:2]) for l in gzip.open(f'{root}/truth.vcf.gz', 'rt') if l[0] != '#'}
ref = pysam.FastaFile(f'{root}/ref.fa')
def run(s, i):
    a = b = i
    while a and s[a-1] == s[i]: a -= 1
    while b+1 < len(s) and s[b+1] == s[i]: b += 1
    return b-a+1
for n in calls:
    b = pysam.AlignmentFile(f'{root}/{n}/map.bam'); R = []; show = []
    for p in sorted(set(calls[n][caller]['false']['snv'])-truth)[:80]:
        c, x = p.split(':'); x = int(x)-1; base = ref.fetch(c, x, x+1); N = {}; dele = 0; t = 0
        for col in b.pileup(c, x, x+1, truncate=True, min_base_quality=0, stepper='all', flag_filter=0xf04):
            for r in col.pileups:
                t += 1
                if r.is_del or r.is_refskip: dele += 1; continue
                k = r.alignment.query_sequence[r.query_position]; N.setdefault(k, []).append((r.alignment.query_qualities[r.query_position], r.alignment.is_reverse, r.alignment.mapping_quality))
        alt = max((k for k in N if k != base), key=lambda k: len(N[k]), default=None)
        if not alt: continue
        a = N[alt]; s = ref.fetch(c, x-20, x+21); near = max(run(s, i) for i in range(17, 24)); st = np.mean([v[1] for v in a])
        R.append((t, len(a), len(a)/max(t, 1), np.mean([v[0] for v in a]), min(st, 1-st), np.mean([v[2] for v in a]), near, dele/max(t, 1))); show.append(f'{s[:20].lower()}{base}>{alt}{s[21:].lower()} {len(a)}/{t}')
    if not R: continue
    r = np.array(R); print(f'{n:10s} {len(r)} places | depth {r[:,0].mean():.1f} alt reads {r[:,1].mean():.1f} share {r[:,2].mean():.2f} quality {r[:,3].mean():.0f} minor strand {r[:,4].mean():.2f} mapq {r[:,5].mean():.0f} longest run near {r[:,6].mean():.1f} deleted {r[:,7].mean():.2f} | alt reads', np.bincount(r[:, 1].astype(int))[:12]); print('   ', '\n    '.join(show[:6]))
