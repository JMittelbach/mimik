"""Where do substitutions sit? By read quality, mapping quality and stretch. where.py PROFILE NAME=ALIGNMENT..."""
import sys, numpy as np, pysam
p = sys.argv[1]; P = f'data/train/{p}/'; ref = {r.name: r.sequence for r in pysam.FastxFile(P+'ref.fa')}; code = np.full(256, 4, np.uint8); code[[65, 67, 71, 84]] = range(4)
G = {k: code[np.frombuffer(v.encode(), np.uint8)] for k, v in ref.items()}; t = np.fromfile(P+'truth.bin', np.uint8) == 1; T, o = {}, 0
for k, v in ref.items(): T[k] = t[o:o+len(v)]; o += len(v)
for a in sys.argv[2:]:
    name, f = a.split('=', 1); R = []; S = []
    for r in pysam.AlignmentFile(f):
        if r.flag & 0xf04 or not r.query_qualities: continue
        x = np.array(r.get_aligned_pairs(matches_only=True)); q = np.frombuffer(r.query_qualities, np.uint8); s = code[np.frombuffer(r.query_sequence.encode(), np.uint8)]
        ok = T[r.reference_name][x[:, 1]]; w = (s[x[:, 0]] != G[r.reference_name][x[:, 1]]) & ok; R.append((q.mean(), r.mapping_quality, ok.sum(), w.sum(), len(q)-r.query_alignment_length, len(q)))
        n = len(x)//500
        if n: b = x[:n*500].reshape(n, 500, 2); S.append(np.stack([w[:n*500].reshape(n, 500).sum(1), ok[:n*500].reshape(n, 500).sum(1), q[b[..., 0]].mean(1)], 1))
    R, S = np.array(R, float), np.concatenate(S); tot = R[:, 2].sum(); print(f'{name}: reads {len(R)}, sub/Mb {1e6*R[:, 3].sum()/tot:.0f}, clipped {100*R[:, 4].sum()/R[:, 5].sum():.1f}%')
    for lab, c, e in (('read quality', 0, (0, 20, 25, 30, 35, 40, 45, 99)), ('mapq', 1, (0, 1, 20, 60, 61))): print('  by', lab, *[f'<{b}: {100*R[m, 2].sum()/tot:.1f}% of bases at {1e6*R[m, 3].sum()/max(1, R[m, 2].sum()):.0f}' for x, b in zip(e, e[1:]) for m in [(R[:, c] >= x) & (R[:, c] < b)]], sep=' | ')
    S = S[S[:, 1] > 400]; r = S[:, 0]/S[:, 1]; print('  stretches of 500: share and error share by rate', *[f'>={k}: {100*(r >= k).mean():.2f}% hold {100*S[r >= k, 0].sum()/S[:, 0].sum():.0f}%' for k in (.01, .03, .06, .1, .2)], '| by quality', *[f'<{b}: {100*((S[:, 2] >= x) & (S[:, 2] < b)).mean():.1f}% at {1e6*S[m, 0].sum()/max(1, S[m, 1].sum()):.0f}' for x, b in zip((0, 15, 20, 25, 30, 40), (15, 20, 25, 30, 40, 99)) for m in [(S[:, 2] >= x) & (S[:, 2] < b)]], sep=' | ', flush=True)
