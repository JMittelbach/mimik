"""Long-read error drivers at confident, variant-free sites. Usage: measure.py EXPORT_DIR PROFILE"""
import sys, json, numpy as np
D, P = sys.argv[1:3]
ST = np.dtype([('read','<u4'),('pos','<u4'),('len','<u2'),('chg','<i2'),('base','u1'),('sub','u1'),('forn','u1'),('clean','u1'),('nb','<u2'),('_','<u2')])
RD = np.dtype([(x,'<u4') for x in ('contig','start','rev','length','c1','c2','mapq','end')])
BS = np.dtype([(x,'u1') for x in ('q','role','call','off')])
ref = ''.join(l.strip() for l in open(f'data/train/{P}/ref.fa') if l[0] != '>'); R = np.frombuffer(ref.encode(), np.uint8)
truth = np.fromfile(f'data/train/{P}/truth.bin', np.uint8); G = len(R)
def load(s): return tuple(np.fromfile(f'{D}/{P}-{s}.{k}', t) for k, t in (('steps',ST),('bases',BS),('reads',RD)))
st, bs, rd = load('train'); vs, _, vr = load('valid')
rev = rd['rev'][st['read']] > 0
ok = (st['clean'] == 1) & (rd['mapq'][st['read']] >= 20)
ind = st['chg'] != 0; sub = st['sub'] > 0; forn = st['forn'] > 0; err = ind | sub | forn
n = st['len'].astype(int); tot = (n * ok).sum()
print(P, 'reads', len(rd), 'clean bases %.0fM' % (tot/1e6), 'per Mb: sub %.0f gained %.0f lost %.0f foreign %.0f' % tuple(1e6*x/tot for x in (
    (sub&ok).sum(), np.clip(st['chg'],0,None)[ok].sum(), np.clip(-st['chg'].astype(int),0,None)[ok].sum(), st['forn'][ok].sum())))
print('1 run length error % (longer/shorter) by base in read orientation')
for l in (1,2,3,4,5,6,8,10,12,15,20):
    m = ok & (n == l); row = []
    for b in range(4):
        k = m & (st['base'] == b); c = k.sum(); row.append(f"{'ACGT'[b]} {100*(st['chg'][k]>0).mean():.2f}/{100*(st['chg'][k]<0).mean():.2f}" if c > 300 else f"{'ACGT'[b]} -")
    print('  ', l, ' '.join(row), 'n', int(m.sum()))
# short tandem repeats of period 2 to 4 around length-one runs
def tract(p):
    same = np.zeros(G, bool); same[p:] = R[p:] == R[:-p]; out = np.zeros(G, np.int32); i = 0
    d = np.diff(np.concatenate([[0], same.view(np.int8), [0]])); a, b = np.where(d == 1)[0], np.where(d == -1)[0]
    for x, y in zip(a, b):
        if y - x >= p * 2 and len(set(ref[x:x+p])) > 1: out[x-p:y] = np.maximum(out[x-p:y], (y - x + p) // p)
    return out
print('2 indel % in short tandem repeats by copy number')
for p in (2,3,4):
    t = tract(p)[st['pos']]; m0 = ok & (n <= 2)
    print('  period', p, ' '.join(f'{lo}-{hi}: {100*ind[m0&(t>=lo)&(t<=hi)].mean():.2f} (n {int((m0&(t>=lo)&(t<=hi)).sum())})' for lo,hi in ((0,0),(3,3),(4,5),(6,8),(9,12),(13,40)) if (m0&(t>=lo)&(t<=hi)).sum()>500))
print('3 context spread, error % over 5-mers centred on isolated bases')
ctx = np.zeros(G, int); code = np.full(256, 0); code[[65,67,71,84]] = range(4); C = code[R]
for o in range(-2,3): ctx = ctx*4 + np.roll(C, -o)
f5 = ctx; r5 = np.zeros(G, int)
for o in range(2,-3,-1): r5 = r5*4 + 3 - np.roll(C, -o)
k5 = np.where(rev, r5[st['pos']], f5[st['pos']]); m = ok & (n == 1)
def by(k, e, K, lo=2000):
    c = np.bincount(k, minlength=K); x = np.bincount(k, e, minlength=K); g = c >= lo; return x[g]/c[g], g
for nm, e in (('sub', sub), ('indel', ind)):
    v, g = by(k5[m], e[m], 1024); o = np.argsort(v); ids = np.where(g)[0]; nmr = lambda i: ''.join('ACGT'[(i>>2*j)&3] for j in range(4,-1,-1))
    print('  ', nm, 'quantiles', np.round(100*np.quantile(v,[0,.1,.5,.9,.99,1]),3), 'highest', [(nmr(ids[i]), round(100*v[i],2)) for i in o[-6:]])
print('4 error % by strand of the genome', [round(100*err[ok&(rev==s)].mean(),3) for s in (False,True)])
print('5 calibration: reported quality, substituted share, share near a wrong run')
first = np.concatenate([[0], np.cumsum(st['nb'])]); sid = np.repeat(np.arange(len(st)), st['nb']); okb = ok[sid]; wb = ind[sid]
for lo,hi in ((0,5),(5,10),(10,15),(15,20),(20,25),(25,30),(30,35),(35,40),(40,50),(50,95)):
    m = okb & (bs['q']>=lo) & (bs['q']<hi)
    if m.sum()>2000: print(f"   Q{lo}-{hi-1} share {m.sum()/okb.sum():.4f} sub {(bs['role'][m]==1).mean():.2e} foreign {(bs['role'][m]==2).mean():.2e} wrong run {wb[m].mean():.2e}")
del sid, okb, wb
print('6 reads: error rate spread and clustering')
nr = len(rd); den = np.bincount(st['read'], n*ok, minlength=nr); num = np.bincount(st['read'], (err&ok), minlength=nr); g = den > 2000; er = num[g]/den[g]
cs = np.concatenate([[0], np.cumsum(bs['q'], dtype=np.int64)]); rb = np.bincount(st['read'], st['nb'], minlength=nr).astype(int); e2 = np.cumsum(rb); mq = (cs[e2]-cs[e2-rb])/np.maximum(rb,1)
print('   error per kb quantiles', np.round(1e3*np.quantile(er,[.05,.25,.5,.75,.95,.99]),2), 'corr log error with mean quality %.2f' % np.corrcoef(mq[g], np.log(er+1e-5))[0,1], 'with log length %.2f' % np.corrcoef(np.log(den[g]), np.log(er+1e-5))[0,1])
# windows of 200 reference bases inside reads
w = (st['pos']//200).astype(np.int64) + st['read'].astype(np.int64)*(G//200+1); u, iv = np.unique(w, return_inverse=True)
wd = np.bincount(iv, n*ok); wn = np.bincount(iv, err&ok); wr = u//(G//200+1); wi = u%(G//200+1); good = wd > 150; rate = np.zeros(nr); rate[g] = er
sr = np.bincount(wi, wn, minlength=G//200+1)/np.maximum(1,np.bincount(wi, wd, minlength=G//200+1))   # site level
x = np.full(len(u), np.nan); e = (rate[wr]*sr[wi]/max(sr[sr>0].mean(),1e-9)+1e-6)*wd; x[good] = ((wn-e)/np.sqrt(e+1e-3))[good]
x = np.clip(x, -10, 10); out = []
for lag in (1,2,5,10,25,50):
    a, b = np.arange(len(u)-lag), np.arange(lag, len(u)); m = (wr[a]==wr[b]) & (wi[b]-wi[a]==lag) & np.isfinite(x[a]) & np.isfinite(x[b]); out.append(f'{lag*200}bp {np.corrcoef(x[a][m],x[b][m])[0,1]:.3f}')
print('   correlation of error excess along reads after read and site effects:', ' '.join(out))
print('   windows of 200 bp: variance over mean of errors %.2f' % (np.nanvar((wn-e)[good])/e[good].mean()))
print('7 recurrence: same site, same strand, two independent sets of runs')
vrev = vr['rev'][vs['read']] > 0; vok = (vs['clean']==1) & (vr['mapq'][vs['read']]>=20); verr = (vs['chg']!=0)|(vs['sub']>0)|(vs['forn']>0)
def site(s, r, o, e):
    k = s['pos'].astype(np.int64)*2 + r; return np.bincount(k[o], minlength=2*G), np.bincount(k[o], e[o].astype(float), minlength=2*G)
a, ae = site(st, rev, ok, err); b, be = site(vs, vrev, vok, verr)
start = np.zeros(G, bool); start[1:] = R[1:] != R[:-1]; idx = np.where(start)[0]; ln = np.zeros(G, int); ln[idx[:-1]] = np.diff(idx)
base2 = np.repeat(C, 2); base2[1::2] = 3 - base2[1::2]; key = np.minimum(np.repeat(ln, 2), 20)*4 + base2
use = (a >= 8) & (b >= 8) & (np.repeat(ln,2) > 0); ka = np.bincount(key[use], ae[use], 84)/np.maximum(1,np.bincount(key[use], a[use], 84)); kb = np.bincount(key[use], be[use], 84)/np.maximum(1,np.bincount(key[use], b[use], 84))
for lo,hi in ((1,1),(2,3),(4,6),(7,30)):
    u = use & (np.repeat(ln,2)>=lo) & (np.repeat(ln,2)<=hi); ea, eb = ka[key[u]]*a[u], kb[key[u]]*b[u]
    cov = ((ae[u]-ea)*(be[u]-eb)).sum()/(ea*eb).sum()
    print(f'   runs {lo}-{hi}: sites {u.sum()} squared coefficient of variation of true site risk {cov:.2f}')
ra = ae/np.maximum(a,1); u = use & (np.repeat(ln,2) <= 6)
for lo,hi in ((0,.001),(.05,.1),(.1,.2),(.2,.35),(.35,.6),(.6,1.01)):
    m = u & (ra>=lo) & (ra<hi); 
    if m.sum(): print(f'   sites failing in {lo:.0%}-{hi:.0%} of training reads: {m.sum()}, share of all errors {ae[m].sum()/ae[u].sum():.3f}, validation failure {be[m].sum()/b[m].sum():.4f}, other strand {np.bincount([0]*m.sum(), be[np.where(m)[0]^1])[0]/max(1,b[np.where(m)[0]^1].sum()):.4f}')
print('8 ends: clip at start, end', [round(((rd[c]>0)&(rd[c]<=200)).mean(),3) for c in ('c1','c2')], 'median size', [np.median(rd[c][(rd[c]>0)&(rd[c]<=200)]) for c in ('c1','c2')])
cum = np.cumsum(n) ; s0 = np.concatenate([[0], np.where(np.diff(st['read'])>0)[0]+1]); off = cum - n - (cum-n)[s0][st['read']]; tail = np.bincount(st['read'], n, minlength=nr)[st['read']] - off
print('   error % by distance from start', [round(100*err[ok&(off>=x)&(off<y)].mean(),2) for x,y in ((0,20),(20,50),(50,200),(200,1000),(1000,5000))], 'from end', [round(100*err[ok&(tail>=x)&(tail<y)].mean(),2) for x,y in ((1,20),(20,50),(50,200),(200,1000),(1000,5000))])
