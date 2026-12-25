"""Errors along whole reads without gaps, clipped or not. ends.py PROFILE NAME=FASTQ... Simulated reads use their headers."""
import sys, gzip, numpy as np, pysam
p = sys.argv[1]; P = f'data/train/{p}/'; ref = {r.name: r.sequence for r in pysam.FastxFile(P+'ref.fa')}; code = np.full(256, 4, np.uint8); code[[65, 67, 71, 84]] = range(4)
G = {k: code[np.frombuffer(v.encode(), np.uint8)] for k, v in ref.items()}; t = np.fromfile(P+'truth.bin', np.uint8) == 1; truth, o = {}, 0
for k, v in ref.items(): truth[k] = t[o:o+len(v)]; o += len(v)
def add(out, chrom, first, rev, s, q):
    n = len(s); x = first-np.arange(n) if rev else first+np.arange(n)
    if x.min() < 0 or x.max() >= len(G[chrom]): return
    g = G[chrom][x]; g = 3-g if rev else g; out.append((np.where(truth[chrom][x] & (s < 4), s != g, 2), q))
def real(split, L, cap=60000):
    out, rng = [], np.random.default_rng(1); bam = pysam.AlignmentFile(P+split+'.bam'); keep = min(1, 1.3*cap/bam.count(until_eof=True))
    for r in pysam.AlignmentFile(P+split+'.bam'):
        if r.flag & 0xf04 or r.mapping_quality < 30 or r.query_length < L or rng.random() > keep or abs(r.template_length) < L or any(o in (1, 2) for o, _ in r.cigartuples): continue
        c5, c3 = (r.cigartuples[-1], r.cigartuples[0]) if r.is_reverse else (r.cigartuples[0], r.cigartuples[-1])
        if c5[0] == 4 and c5[1] > 5: continue   # chimeras and structural variants
        if c3[0] == 4:
            k = c3[1]; g = ref[r.reference_name][r.reference_start-k:r.reference_start] if r.is_reverse else ref[r.reference_name][r.reference_end:r.reference_end+k]; y = r.query_sequence[:k] if r.is_reverse else r.query_sequence[-k:]
            if np.mean(r.query_qualities[:k] if r.is_reverse else r.query_qualities[-k:]) >= 20 or k >= 10 and sum(i != j for i, j in zip(g, y)) > .65*k: continue
        s, q = code[np.frombuffer(r.query_sequence.encode(), np.uint8)], np.frombuffer(r.query_qualities, np.uint8); c = r.cigartuples
        if r.is_reverse: add(out, r.reference_name, r.reference_end-1+(c[-1][1] if c[-1][0] == 4 else 0), True, (np.where(s < 4, 3-s, 4)[::-1])[:L], q[::-1][:L])
        else: add(out, r.reference_name, r.reference_start-(c[0][1] if c[0][0] == 4 else 0), False, s[:L], q[:L])
    return out
def sim(f, L, cap=60000):
    out = []
    for r in (r for i in (1, 2) for r, _ in zip(pysam.FastxFile(f.replace('R1', f'R{i}')), range(cap//2))):
        d = dict(x.split('=') for x in r.comment.split()); c, ab = d['ref'].rsplit(':', 1); a, b = map(int, ab.split('-'))
        if b-a+1 != L: continue   # a gap or a short fragment
        s = code[np.frombuffer(r.sequence.encode(), np.uint8)]; add(out, c, b-1 if d['strand'] == '-' else a-1, d['strand'] == '-', s, np.frombuffer(r.quality.encode(), np.uint8)-33)
        if len(out) >= cap: break
    return out
def show(name, out):
    w = np.stack([x[0] for x in out]); q = np.stack([x[1] for x in out]); k = w < 2; e = w == 1; n = e.sum(1); L = w.shape[1]; e1 = e[:, :-1]; tail = e[:, -50:].sum(1)
    print(f'{name:8s} reads {len(w)} wrong/Mb {1e6*e.sum()/k.sum():.0f} by fifth', *[f'{1e6*e[:, a:a+L//5].sum()/k[:, a:a+L//5].sum():.0f}' for a in range(0, L-4, L//5)], '| after a wrong base', *[f'{(e[:, d:] & e[:, :-d]).sum()/(e[:, :-d] & k[:, d:]).sum():.3f}' for d in (1, 3, 10, 30)],
          '| last 30: reads % with >=5,10,15,20 wrong', *[f'{100*(e[:, -30:].sum(1) >= x).mean():.2f}' for x in (5, 10, 15, 20)], 'their mean quality %.1f' % (q[:, -30:][e[:, -30:].sum(1) >= 10].mean()), 'indels skipped',
          '| reads with >=1,2,5,10,20 wrong %', *[f'{100*(n >= x).mean():.2f}' for x in (1, 2, 5, 10, 20)], '| by quality', *[f'{e[(q >= a) & (q < b) & k].mean() if ((q >= a) & (q < b) & k).any() else 0:.1e}' for a, b in ((0, 10), (10, 20), (20, 30), (30, 37), (37, 60))], '| share', *[f'{100*((q >= a) & (q < b)).mean():.2f}' for a, b in ((0, 10), (10, 20), (20, 30), (30, 37), (37, 60))], flush=True)
if __name__ == '__main__':
    first = next(iter(pysam.FastxFile(P+'train_1.fq'))); L = int(np.median([len(r.sequence) for r, _ in zip(pysam.FastxFile(P+'train_1.fq'), range(500))])); show('train', real('train', L)); show('valid', real('valid', L))
    for a in sys.argv[2:]: n, f = a.split('=', 1); show(n, sim(f, L))
