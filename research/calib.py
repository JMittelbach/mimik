"""Error rate by stated quality, substitutions and foreign bases apart. calib.py PROFILE NAME..."""
import sys; sys.path.insert(0, 'research'); from common import *
p = sys.argv[1]
for n in sys.argv[2:]:
    f = f'{EX}/{p}{"-" if n in ("train", "valid") else "="}{n}'; st = np.fromfile(f+'.steps', ST); bs = np.fromfile(f+'.bases', BS); c = np.repeat(st['clean'] > 0, st['nb']); bs = bs[c]
    print(p, n, ' '.join(f"q{lo}: {100*len(b)/len(bs):.1f}% sub {1e6*(b['role']==1).mean():.0f} for {1e6*(b['role']==2).mean():.0f}" for lo in range(0, 52, 5) if len(b := bs[(bs['q'] >= lo) & (bs['q'] < lo+5)])))
