"""Where do callers go wrong on real reads but not on simulated ones? mistakes.py FOLDER CALLER"""
import json, sys, numpy as np, pysam
from collections import Counter
root, caller = f'data/calling/{sys.argv[1]}', sys.argv[2]; calls = json.load(open(f'{root}/calls.json')); names = [n for n in calls]
rng = np.random.default_rng(1); ref = pysam.FastaFile(f'{root}/ref.fa')
def look(bam, places):
    d, mq, bq, clip, strand, alt = [], [], [], [], [], []
    for p in places:
        c, x = p.split(':'); x = int(x)-1; base = ref.fetch(c, x, x+1); n = 0; m = []; cl = 0; s = Counter(); a = 0
        for r in bam.fetch(c, x, x+1):
            if r.flag & 0xf04: continue
            n += 1; m.append(r.mapping_quality); cl += any(o in (4, 5) for o, _ in r.cigartuples)
        for col in bam.pileup(c, x, x+1, truncate=True, min_base_quality=0, stepper='all'):
            for r in col.pileups:
                if r.is_del or r.is_refskip: continue
                if r.alignment.query_sequence[r.query_position] != base: a += 1; s[r.alignment.is_reverse] += 1; bq.append(r.alignment.query_qualities[r.query_position])
        d.append(n); mq.append(np.mean(m) if m else 0); clip.append(cl/max(n, 1)); alt.append(a/max(n, 1)); strand.append(max(s.values(), default=0)/max(1, sum(s.values())))
    return f'n {len(places)} depth {np.mean(d):.1f} (sd {np.std(d):.1f}) mapq {np.mean(mq):.0f} clipped reads {np.mean(clip):.2f} alt share {np.mean(alt):.2f} alt quality {np.mean(bq) if bq else 0:.0f} one strand {np.mean(strand):.2f}'
any_places = [f'{c}:{x}' for c in ref.references for x in rng.integers(30000, ref.get_reference_length(c)-30000, 400)]
for n in names:
    if n.endswith(('23', '-b')): continue
    b = pysam.AlignmentFile(f'{root}/{n}/map.bam'); x = calls[n][caller]; print(f'\n{n}\n  anywhere  ', look(b, any_places))
    for kind in ('missed', 'false'):
        for t in ('snv', 'indel'):
            pl = x[kind][t]; pos = sorted((p.split(':')[0], int(p.split(':')[1])) for p in pl); near = sum(any(0 < abs(a[1]-o[1]) < 200 and a[0] == o[0] for o in pos[max(0, i-2):i+3]) for i, a in enumerate(pos))
            print(f'  {kind} {t:5s}', look(b, pl), f'near another {near/max(1,len(pl)):.2f}')
a, b = (set(calls[f'real-{h}'][caller]['false']['snv']) for h in 'ab'); print('false snv shared by both halves', len(a & b), 'of', len(a), len(b))
