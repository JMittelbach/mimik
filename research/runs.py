"""Length errors by homopolymer length and recurring sites, by the trainer's definition. runs.py PROFILE NAME..."""
import sys; sys.path.insert(0, 'research'); from common import *
p = sys.argv[1]
for n in sys.argv[2:]:
    st = np.fromfile(f'{EX}/{p}{"-" if n in ("train", "valid") else "="}{n}.steps', ST); st = st[st['clean'] > 0]; o = []
    for lo, hi in ((1, 1), (2, 2), (3, 5), (6, 8), (9, 11), (12, 15), (16, 99)):
        k = (st['len'] >= lo) & (st['len'] <= hi); x = st[k]
        if len(x): o.append(f"{lo}-{hi}: {len(x)} short {100*(x['chg']<0).mean():.2f} long {100*(x['chg']>0).mean():.2f} sub {100*(x['sub']>0).mean():.2f}")
    pos = st['pos'].astype(np.int64); d = np.bincount(pos); e = np.bincount(pos, (st['chg'] != 0) | (st['sub'] > 0)); k = d >= 10; r = e[k]/d[k]; tot = e[k].sum()
    print(p, n, '|', ' | '.join(o), '\n   sites with depth >=10:', k.sum(), 'share of errors at sites with error rate', ' '.join(f'>={c}: {100*e[k][r >= c].sum()/tot:.1f}%' for c in (.1, .2, .3, .5)))
