"""Fit nested hidden-state designs on training runs and score validation runs. ladder.py PROFILE STEPS NAME..."""
import sys, time, pickle, numba as nb, numpy as np
from common import *; from hmm import HMM
nb.set_num_threads(2)
D = dict(classes=dict(), states=dict(C=8, K=12, moving=True), statesctx=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=1),
         classesctx=dict(wide=True, bases4=True, D=6), full=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=6), full5=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=6, prev=5),
         small=dict(C=6, K=8, moving=True, wide=True, bases4=True, D=4), full1=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=6, prev=1), full2=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=6, prev=2), slope=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=6, prev=5, slope=True), plain2=dict(C=8, K=12, moving=True, wide=True, bases4=True, D=1, prev=2, slope=True), k20=dict(C=8, K=20, moving=True, wide=True, bases4=True, D=6))
p, budget = sys.argv[1], int(float(sys.argv[2])); R = reference(p); tr = load(EX/f'{p}-train', R, budget); va = load(EX/f'{p}-valid', R, budget//2)
print(p, 'train reads', len(tr['ends'])-1, 'valid reads', len(va['ends'])-1, 'valid bases', len(va['q']), flush=True)
for n in sys.argv[3:]:
    t = time.time(); m = HMM(**D[n], name=n).fit(tr, log=lambda *a, **k: None); e, q, s = m.score(va)
    print(f'{p} {n:11s} errors {e:.5f} qualities {q:.5f} total {s:.5f} per base, numbers {m.size()/1e6:.2f}M, {time.time()-t:.0f} s', flush=True); pickle.dump(m, open(EX/f'{p}-{n}.pkl', 'wb'))
