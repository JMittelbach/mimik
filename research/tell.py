"""Can a classifier tell sets apart? 0.5 is no better than guessing. tell.py PROFILE NAME..."""
import sys, numpy as np, warnings
from common import *; from sklearn.ensemble import HistGradientBoostingClassifier as GB; from sklearn.model_selection import GroupKFold; from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); W = 200
def features(prefix):
    """Windows of 200 steps, and whole reads. Only confident sequence away from known variants."""
    st, bs, rd = (np.fromfile(f'{prefix}.{k}', t) for k, t in (('steps',ST),('bases',BS),('reads',RD))); b0 = np.concatenate([[0], np.cumsum(st['nb'], dtype=np.int64)]); n = np.bincount(st['read'], minlength=len(rd)); s0 = np.concatenate([[0], np.cumsum(n)]); X, G = [], []; Y = []
    rng = np.random.default_rng(3)
    for r in range(len(rd)):
        rows = []; lo, hi = s0[r], s0[r+1]
        if hi-lo > TRUNC: lo += rng.integers(0, hi-lo-TRUNC+1); hi = lo+TRUNC   # reads from the tool are cut like the real ones
        for a in range(lo+1, hi-W, W):
            s = st[a:a+W]; c = s['clean'] > 0
            if c.mean() < .9: continue
            q = bs['q'][b0[a]:b0[a+W]].astype(float)
            if len(q) < 100: continue
            z = q-q.mean(); v = (z*z).mean()+1e-6; er = ((s['chg'] != 0) | (s['sub'] > 0) | (s['forn'] > 0)) & c; low = np.concatenate([[0], (q < np.median(q)-10).astype(int), [0]]); d = np.diff(low); runs = np.where(d == -1)[0]-np.where(d == 1)[0]; i = np.where(er)[0]; f = np.minimum(b0[a:a+W]-b0[a], len(q)-1); fq = q[f]
            rows.append([q.mean(), v**.5, q.min(), *np.quantile(q, (.05, .1, .25, .5, .75)), *[(z[k:]*z[:-k]).mean()/v for k in (1, 2, 4, 8, 16)], np.abs(np.diff(q)).mean(), runs.max() if len(runs) else 0, len(runs), (s['chg'][c] > 0).sum(), (s['chg'][c] < 0).sum(), (s['sub'][c] > 0).sum(), (s['forn'][c] > 0).sum(), er[s['len'] > 3].sum(), (np.diff(i) < 5).sum(), fq[er].mean() if er.any() else -1, fq[er].min() if er.any() else -1, fq[s['len'] > 3].mean()-fq.mean() if (s['len'] > 3).any() else 0, len(np.unique(q))])
        if len(rows) >= 5: x = np.array(rows); X.append(x); G += [r]*len(x); Y.append([*x.mean(0), *x.std(0), *[np.corrcoef(x[1:, j], x[:-1, j])[0, 1] if x[:, j].std() > 0 else 0 for j in (0, 1, 17, 18)], len(x)])
    return np.concatenate(X), np.array(G), np.nan_to_num(np.array(Y))
def auc(a, b, ga, gb):
    X = np.concatenate([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; g = np.r_[ga, gb]; p = np.zeros(len(y))   # the same template never sits in both train and test
    for i, j in GroupKFold(5).split(X, y, g): p[j] = GB(max_iter=120, learning_rate=.08, random_state=1).fit(X[i], y[i]).predict_proba(X[j])[:, 1]
    return roc_auc_score(y, p)
def recurrence(prefix, G):
    """Pairs of reads wrong at the same site and strand, relative to chance given run length and base."""
    st, _, rd = (np.fromfile(f'{prefix}.{k}', t) for k, t in (('steps',ST),('reads',RD),('reads',RD))); ok = st['clean'] > 0; st = st[ok]; e = (st['chg'] != 0) | (st['sub'] > 0) | (st['forn'] > 0); rate = np.bincount(st['read'], e, minlength=len(rd))/np.maximum(1, np.bincount(st['read'], minlength=len(rd))); good = rate[st['read']] < np.quantile(rate, .75); st, e = st[good], e[good]
    k = st['pos'].astype(np.int64)*2 + rd['rev'][st['read']]; cl = np.minimum(st['len'], 20).astype(int)*4+st['base']; r = (np.bincount(cl, e, minlength=100)/np.maximum(1, np.bincount(cl, minlength=100)))[cl]; short = st['len'] <= 3; k, e, r = k[short], e[short], r[short]
    n, c, ex = np.bincount(k), np.bincount(k, e), np.bincount(k, r); return (c*(c-1)).sum()/np.maximum(1e-9, (ex*ex*(1-1/np.maximum(n, 1))).sum())
if __name__ == '__main__':
    p = sys.argv[1]; base = features(EX/f'{p}=real'); names = 'q mean,sd,min,q05,q10,q25,q50,q75,ac1,ac2,ac4,ac8,ac16,step,lowrun,lowruns,gain,loss,sub,foreign,longrun err,close err,q err,q err min,q long,levels'.split(',')
    print(p, 'real recurrence %.2f' % recurrence(EX/f'{p}=real', 0))
    for n in sys.argv[2:]:
        o = features(EX/f'{p}={n}'); d = (o[0].mean(0)-base[0].mean(0))/(base[0].std(0)+1e-9); w = np.argsort(-np.abs(d))[:5]
        print(f"{p} {n:11s} window AUC {auc(base[0], o[0], base[1], o[1]):.3f} read AUC {auc(base[2], o[2], np.arange(len(base[2])), np.arange(len(o[2]))):.3f} recurrence {recurrence(EX/f'{p}={n}', 0):.2f} largest shifts (sd) " + ', '.join(f'{names[i]} {d[i]:+.2f}' for i in w), flush=True)
