"""Mean quality by run length and position, real against simulated. homo.py PROFILE NAME..."""
import sys, numpy as np; from common import *
p = sys.argv[1]
for n in ['real', *sys.argv[2:]]:
    st = np.fromfile(EX/f'{p}={n}.steps', ST); bs = np.fromfile(EX/f'{p}={n}.bases', BS); sid = np.repeat(np.arange(len(st)), st['nb']); L = st['len'][sid]; ok = (st['clean'][sid] > 0) & (st['chg'][sid] == 0) & (bs['role'] == 0); last = bs['off'] + 1 == st['nb'][sid]; r = []
    for l in (1, 2, 3, 4, 5, 6, 8): m = ok & (L == l); r.append(f"{l}: " + ' '.join(f"{bs['q'][m & (bs['off'] == o)].mean():.1f}" for o in range(l)))
    print(f'{n:8s}', ' | '.join(r)); nb = np.zeros(len(st)); q0 = bs['q'].astype(float)
    print('         by base, length 4 first/last:', ' '.join(f"{'ACGT'[b]} {q0[ok&(L==4)&(bs['call']==b)&(bs['off']==0)].mean():.1f}/{q0[ok&(L==4)&(bs['call']==b)&last].mean():.1f}" for b in range(4)))
