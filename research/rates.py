"""Error rates per run by the trainer's definition. rates.py PROFILE NAME..."""
import sys; sys.path.insert(0, 'research'); from common import *
p = sys.argv[1]
for n in sys.argv[2:]:
    st, bs, rd = (np.fromfile(f'{EX}/{p}{"-" if n in ("train", "valid") else "="}{n}.{k}', t) for k, t in (('steps', ST), ('bases', BS), ('reads', RD))); c = st['clean'] > 0; b = np.where(c, st['len'], 0).sum()
    q = np.add.reduceat(bs['q'].astype(float), np.r_[0, np.cumsum(st['nb'].astype(int))[:-1]].clip(0, len(bs)-1)); r = st['read']; m = np.bincount(r, st['nb']); mq = np.bincount(r, q)/np.maximum(1, m)
    f = lambda k: f"sub {1e6*(st['sub'][k] > 0).sum()/st['len'][k].sum():.0f} gained {1e6*np.maximum(0, st['chg'][k]).sum()/st['len'][k].sum():.0f} lost {-1e6*np.minimum(0, st['chg'][k]).sum()/st['len'][k].sum():.0f} foreign {1e6*st['forn'][k].sum()/st['len'][k].sum():.0f}"
    print(p, n, 'reads', len(rd), 'clean share %.3f' % c.mean(), '| clean:', f(c), '| Q<25 reads hold %.3f' % (st['len'][c & (mq[r] < 25)].sum()/b), f(c & (mq[r] < 25)), '| others', f(c & (mq[r] >= 25)))
