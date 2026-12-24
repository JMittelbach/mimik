"""Which single features expose each Illumina model, and what remains without them."""
import sys, pickle, numpy as np, short; from short import *; sys.modules["__main__"].__dict__.update(Hidden=short.Hidden, Current=short.Current, Alpha=short.Alpha, Tables=short.Tables)
from sklearn.metrics import roc_auc_score
v = load('valid', 12000); w = load('train', 12000)
def feat(q):
    q = q.astype(np.float32); f = {}
    for m in (0, 1):
        y = q[:, m]; z = y-y.mean(1, keepdims=True); s = (z*z).mean(1)+1e-3; p = f'r{m+1} '; d = np.diff(y, axis=1)
        f |= {p+'mean': y.mean(1), p+'sd': s**.5, p+'min': y.min(1), p+'q05': np.quantile(y, .05, axis=1), p+'median': np.median(y, 1), p+'same': (d == 0).mean(1), p+'step': np.abs(d).mean(1), p+'low': (y < 20).sum(1), p+'lowruns': (np.diff((y < 20).astype(int), axis=1) == 1).sum(1)}
        f |= {p+f'lag{k}': (z[:, k:]*z[:, :-k]).mean(1)/s for k in (1, 2, 5, 10, 25)}; f |= {p+f'cycles{a}': y[:, a:a+b].mean(1) for a, b in ((0, 5), (5, 20), (25, 50), (100, 50), (200, 47))}
        f |= {p+'dips': ((d[:, :-1] < -5) & (d[:, 1:] > 5)).sum(1), p+'top': (y >= 38).mean(1), p+'values': np.array([len(np.unique(r)) for r in y]), p+'last bad': np.argmax((y[:, ::-1] >= 30), 1)}
    return f
R = feat(v['q'])
for n in sys.argv[1:]:
    q = w['q'] if n == 'real2' else np.load(DIR/'ill-net.npy') if n == 'net' else pickle.load(open(DIR/f'ill-{n}.pkl', 'rb')).sample(v, 3)
    F = feat(q); a = {k: roc_auc_score(np.r_[np.zeros(len(R[k])), np.ones(len(F[k]))], np.r_[R[k], F[k]]) for k in R}; o = sorted(a, key=lambda k: -abs(a[k]-.5))[:9]
    print(n, ', '.join(f'{k} {a[k]:.2f} ({R[k].mean():.2f}->{F[k].mean():.2f})' for k in o), flush=True)
