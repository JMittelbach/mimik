"""Which single features separate simulated long reads from real ones? feature.py PROFILE NAME"""
import sys, re, numpy as np
sys.path.insert(0, 'research'); from tell import *
p, n = sys.argv[1:3]; names = re.search(r"names = '([^']+)'", open('research/tell.py').read()).group(1).split(','); a, b = features(EX/f'{p}=real'), features(EX/f'{p}={n}'); W_ = names; K = len(names)
def one(x, y): return roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y])
w = [(one(a[0][:, i], b[0][:, i]), m) for i, m in enumerate(names)]; rn = ['mean '+m for m in names]+['spread '+m for m in names]+['follow '+m for m in ('q mean', 'sd', 'loss', 'sub')]+['windows']
r = [(one(a[2][:, i], b[2][:, i]), rn[i], np.median(a[2][:, i]), np.median(b[2][:, i])) for i in range(a[2].shape[1])]
print(p, n, 'windows', ', '.join(f'{m} {v:.2f}' for v, m in sorted(w, key=lambda x: -abs(x[0]-.5))[:10])); print('  reads', ', '.join(f'{m} {v:.2f} ({x:.3g} vs {y:.3g})' for v, m, x, y in sorted(r, key=lambda x: -abs(x[0]-.5))[:18]))
