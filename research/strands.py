"""False SNV calls by strand and support. Those seen on both strands at high quality are mostly not sequencing errors. strands.py CALLING_FOLDER SET..."""
import sys, numpy as np, pysam
root = sys.argv[1]
for name in sys.argv[2:]:
  for caller in ('clair3', 'bcftools'):
    R = []; bam = pysam.AlignmentFile(f'{root}/{name}/map.bam')
    for v in pysam.VariantFile(f'{root}/{name}/eval-{caller}/fp.vcf.gz'):
        if len(v.ref) != 1 or len(v.alts[0]) != 1: continue
        a = v.alts[0]; F = [0, 0]; D = [0, 0]; q = []; mq = []
        for x in bam.fetch(v.chrom, v.pos-1, v.pos):
            if x.flag & 0xf04: continue
            i = {r: i for i, r in x.get_aligned_pairs(matches_only=True)}.get(v.pos-1)
            if i is None: continue
            D[x.is_reverse] += 1
            if x.query_sequence[i] == a: F[x.is_reverse] += 1; q.append(x.query_qualities[i]); mq.append(x.mapping_quality)
        n = sum(F); R.append((n, n/max(1, sum(D)), max(F)/max(1, n), np.mean(q) if q else 0, np.mean(mq) if mq else 0, sum(D), min(F) == 0))
    R = np.array(R, float); one = R[:, 6] > 0
    print(f'{name:9s} {caller:8s} n {len(R)} alt reads {R[:,0].mean():.1f} fraction {R[:,1].mean():.2f} one strand {one.mean():.2f} alt quality {R[:,3].mean():.0f} mapping quality {R[:,4].mean():.0f} depth {R[:,5].mean():.1f} | one strand only: alt {R[one,0].mean():.1f} quality {R[one,3].mean():.0f}', flush=True)
