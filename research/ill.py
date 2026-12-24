"""Export Illumina pairs and measure error drivers with truth. ill.py export|measure DIR"""
import sys, numpy as np, pysam
P='data/train/hiseq-2500/'; D=sys.argv[2]; L=247
ref={}; 
for l in open(P+'ref.fa'):
    if l[0]=='>': k=l[1:].strip(); ref[k]=''
    else: ref[k]+=l.strip()
truth=np.fromfile(P+'truth.bin',np.uint8); code=np.full(256,4,np.uint8); code[[65,67,71,84]]=range(4)
off={}; o=0
for k,s in ref.items(): off[k]=o; o+=len(s)
R=np.concatenate([code[np.frombuffer(s.encode(),np.uint8)] for s in ref.values()])
def export(split, cap):
    """Per cycle: quality, state (0 right 1 wrong 2 unknown 3 inserted 4 clipped), context prev*4+cur, called, site. Read orientation."""
    pend={}; out=[]
    for r in pysam.AlignmentFile(P+split+'.bam'):
        if r.is_secondary or r.is_supplementary or r.is_unmapped or r.mate_is_unmapped or r.query_length<L or r.is_reverse==r.mate_is_reverse or not 0<abs(r.template_length)<=3000 or r.mapping_quality<30: continue
        n=r.query_length; q=np.frombuffer(r.query_qualities,np.uint8).copy(); s=code[np.frombuffer(r.query_sequence.encode(),np.uint8)]
        st=np.full(n,2,np.uint8); cx=np.full(n,255,np.uint8); site=np.full(n,-1,np.int32); dl=np.zeros(n,np.uint8); i=0; p=r.reference_start+off[r.reference_name]; rv=r.is_reverse
        for op,k in r.cigartuples:
            if op==0:
                a=np.arange(p,p+k); w=s[i:i+k]!=R[a]; good=truth[a]==1; good[s[i:i+k]>3]=False
                st[i:i+k]=np.where(good,w,2); prev=3-R[np.minimum(a+1,len(R)-1)] if rv else R[a-1]; cur=3-R[a] if rv else R[a]
                cx[i:i+k]=prev*4+cur; site[i:i+k]=a; i+=k; p+=k
            elif op==1: st[i:i+k]=3; i+=k
            elif op==2:
                if i<n and truth[p:p+k].min()==1: dl[i]=min(k,255)
                p+=k
            elif op==4: st[i:i+k]=4; i+=k
        call=s
        if rv: q,st,cx,site,call,dl=q[::-1],st[::-1],cx[::-1],site[::-1],np.where(s<4,3-s,4)[::-1].astype(np.uint8),dl[::-1]
        rec=(q[:L],st[:L],cx[:L],call[:L],site[:L],dl[:L],rv,abs(r.template_length)); m=pend.pop(r.query_name,None)
        if m is None: pend[r.query_name]=(r.is_read2,rec); continue
        a,b=(m[1],rec) if r.is_read2 else (rec,m[1]); out.append((a,b,r.query_name.split(':')[2]))
        if len(out)>=cap: break
    rng=np.random.default_rng(1); ix=rng.permutation(len(out)); out=[out[i] for i in ix]
    np.savez(f'{D}/ill-{split}.npz',**{n:np.stack([np.stack([p[m][j] for m in (0,1)]) for p in out]) for j,n in enumerate(('q','st','cx','call','site','dl','rev','tlen'))},run=np.array([p[2] for p in out])); print(split,len(out))
if sys.argv[1]=='export':
    from multiprocessing import Pool
    with Pool(2) as p: p.starmap(export,[('train',400000),('valid',160000)])
    sys.exit()
def load(s): z=np.load(f'{D}/ill-{s}.npz'); return {k:z[k] for k in z.files}
T,V=load('train'),load('valid'); q,st,cx=T['q'],T['st'],T['cx']; ok=st<2; w=st==1; print('pairs',len(q),len(V['q']),'sub/Mb train %.0f valid %.0f'%(1e6*w.sum()/ok.sum(),1e6*(V['st']==1).sum()/(V['st']<2).sum()))
print('inserted/Mb %.1f deleted/Mb %.1f'%(1e6*(st==3).sum()/ok.sum(),1e6*T['dl'].sum()/ok.sum()),'clipped base share %.4f'%(st==4).mean())
qs=np.unique(q); print('alphabet',len(qs),'rate by Q',{int(x):f'{w[ok&(q==x)].mean():.1e}' for x in qs[::4]})
# trinucleotide-like context, per quality group, and longer context upstream
site=T['site']; rv=T['rev'][:,:,None]; 
def upstream(k): 
    s=np.where(rv,site+k,site-k); s=np.clip(s,0,len(R)-1); b=R[s]; return np.where(rv,3-b,b)
c=np.zeros(q.shape,np.int32)
for k in (4,3,2,1,0): c=c*4+upstream(k)
c=c%1024
for lo,hi in((0,19),(20,29),(30,36),(37,41)):
    m=ok&(q>=lo)&(q<=hi); n=np.bincount(c[m],minlength=1024); e=np.bincount(c[m],w[m],minlength=1024); g=n>3000; r=e[g]/n[g]; oi=np.argsort(r); ids=np.where(g)[0]
    nm=lambda i:''.join('ACGT'[(i>>2*j)&3] for j in range(4,-1,-1)); print(f'  Q{lo}-{hi} rate {w[m].mean():.1e} by five bases ending here: q10 {np.quantile(r,.1):.1e} q90 {np.quantile(r,.9):.1e} max',[(nm(ids[i]),f'{r[i]:.1e}') for i in oi[-4:]])
# dependence between errors after quality: observed vs expected neighbours
p=np.zeros(42); 
for x in qs: p[x]=w[ok&(q==x)].mean() if (ok&(q==x)).any() else 0
e=np.where(ok,p[q],0); d=np.where(ok,w-e,0)
print('  excess error correlation given quality, by distance',{k:round(float((d[:,:,k:]*d[:,:,:-k]).sum()/(e[:,:,k:]*e[:,:,:-k]).sum()),2) for k in(1,2,5,10,30,100)},'between mates %.2f'%((d[:,0].sum(1)*d[:,1].sum(1)).sum()/(e[:,0].sum(1)*e[:,1].sum(1)).sum()))
def site_table(X):
    m=X['st']<2; pq=p[np.minimum(X['q'],41)]; k=(X['site'].astype(np.int64)*2+X['rev'][:,:,None])[m]; G=2*len(R); return np.bincount(k,minlength=G),np.bincount(k,(X['st']==1)[m],minlength=G),np.bincount(k,pq[m],minlength=G)
a,b=site_table(T),site_table(V); u=(a[0]>=20)&(b[0]>=8); print('recurrence: strand sites',u.sum(),'squared CV of site risk given quality %.2f'%(((a[1]-a[2])*(b[1]-b[2]))[u].sum()/(a[2]*b[2])[u].sum()))
r=a[1]/np.maximum(a[0],1)
for lo,hi in((.03,.06),(.06,.12),(.12,.25),(.25,1.01)):
    m=u&(r>=lo)&(r<hi); 
    if m.sum(): o=np.where(m)[0]^1; print(f'  sites failing in {lo:.0%}-{hi:.0%}: {m.sum()} share of errors {a[1][m].sum()/a[1][u].sum():.3f} validation {b[1][m].sum()/b[0][m].sum():.3f} expected from quality {b[2][m].sum()/b[0][m].sum():.4f} other strand {b[1][o].sum()/max(1,b[0][o].sum()):.4f}')
# does quality itself drop at recurring sites
sq=np.bincount(((site.astype(np.int64)*2+rv))[ok],q[ok].astype(float),minlength=2*len(R)); uu=u&(r>=.06); print('  mean quality at sites failing over 6%% %.1f, elsewhere %.1f'%(sq[uu].sum()/a[0][uu].sum(),sq[u&~uu].sum()/a[0][u&~uu].sum()))
rr=np.corrcoef((sq/np.maximum(a[0],1))[u],(np.bincount((V['site'].astype(np.int64)*2+V['rev'][:,:,None])[V['st']<2],V['q'][V['st']<2].astype(float),minlength=2*len(R))/np.maximum(b[0],1))[u])[0,1]; print('  correlation of mean site quality between run sets %.2f'%rr)
