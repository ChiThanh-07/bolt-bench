"""columns.py CASE NSETS TIME SEED OUT : legs in columns (one_way), small pieces into the holes, engine from there."""
import sys,json,time,os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path.insert(0,sys.argv[6])
import numpy as np
from dataclasses import replace
from scipy.optimize import milp,LinearConstraint,Bounds
from finals_core.schema import load_instance,make_placement,marker_length
from finals_core.nesting import lns
from finals_core.nesting.spyrrow_engine import NestRequest,nest_marker
from finals_core.nesting.fallback import check_one_marker
X=4.0;GAP=0.3
def prof(v,n):
    x=(np.arange(n)+.5)*X;t=np.full(n,-1e9);b=np.full(n,1e9)
    for (x0,y0),(x1,y1) in zip(v,np.roll(v,-1,0)):
        lo,hi=min(x0,x1),max(x0,x1);k=(x>=lo-X/2)&(x<=hi+X/2)
        if hi>lo:
            e=(y1-y0)/(x1-x0);m=np.maximum(y0+(np.clip(x[k]-X/2,lo,hi)-x0)*e,y0+(np.clip(x[k]+X/2,lo,hi)-x0)*e);q=np.minimum(y0+(np.clip(x[k]-X/2,lo,hi)-x0)*e,y0+(np.clip(x[k]+X/2,lo,hi)-x0)*e)
            t[k]=np.maximum(t[k],m);b[k]=np.minimum(b[k],q)
        for q,w in((x0,y0),(x1,y1)):
            m=min(n-1,max(0,int(q/X)));t[m]=max(t[m],w);b[m]=min(b[m],w)
    return t,b
def legs(inst):
    big=lns.split_big(inst,{s:1 for s in inst.sizes()})
    out=[]
    for s in inst.sizes():
        for p in inst.pieces_of(s):
            if (s,p.id) in big:
                v=np.array(p.placed(0,0,0),float);lo=v.min(0);out.append((s,p,v-lo,-lo))
    return out
def plan(inst,L,N,seed):
    W=inst.W;n=len(L);wid=np.array([l[2][:,0].max() for l in L]);best={}
    for p in np.arange(np.ceil(wid.min()/X)*X,wid.max()+4*X,3*X):
        m=int(round(p/X));ok=[i for i in range(n) if wid[i]<=p]
        if len(ok)<2:continue
        T=np.array([prof(L[i][2],m)[0] for i in ok]);B=np.array([prof(L[i][2],m)[1] for i in ok]);G=np.full((len(ok),)*2,1e9);D=np.zeros_like(G)
        for s in range(0,m,2):
            g=(T[:,None,:]-np.roll(B,s,1)[None]).max(2);k=g<G;G[k]=g[k];D[k]=s*X
        hi=T.max(1)
        for k in(3,4,5):
            if len(ok)**k>1.3e6:continue
            q=np.array(np.meshgrid(*[np.arange(len(ok))]*k)).reshape(k,-1);h=sum(G[q[r],q[r+1]] for r in range(k-1))+hi[q[-1]]+GAP*k
            f=np.nonzero(h<=W)[0]
            a=np.array(ok)[q[:,f]];srt=np.sort(a,0);code=np.ravel_multi_index(srt,(n,)*k);o=np.lexsort((h[f],code));_,first=np.unique(code[o],return_index=True)
            for z in o[first]:
                key=tuple(srt[:,z])
                if key not in best or p<best[key][0]:
                    s=q[:,f[z]];best[key]=(p,[ok[i] for i in s],[G[s[r],s[r+1]]+GAP for r in range(k-1)],[D[s[r],s[r+1]] for r in range(k-1)])
    ks=list(best);S=inst.sizes();M=np.zeros((n,len(ks)))
    for a,q in enumerate(ks):
        for i in q:M[i,a]+=1
    ar=np.array([l[1].area for l in L]);per=np.array([best[k][0] for k in ks])
    sc=per*W-ar@M;rng=np.random.default_rng(seed);use=np.argsort(sc/per+rng.normal(0,2,len(ks)))[:900]
    M=M[:,use];C=np.zeros((n,len(S)))
    for i,l in enumerate(L):C[i,S.index(l[0])]=l[1].quantity
    setA=np.array([inst.ratio_area({s:1}) for s in S]);lam=1/(W*.9)
    c=np.r_[per[use],-lam*setA];A=np.block([[M,-C],[np.zeros((1,M.shape[1])),np.ones((1,len(S)))]])
    r=milp(c,constraints=LinearConstraint(A,np.r_[np.zeros(n),N],np.r_[np.zeros(n),N]),integrality=np.ones(len(c)),bounds=Bounds(0,N),options={"time_limit":12,"mip_rel_gap":.004})
    if r.x is None:return None
    x=np.rint(r.x).astype(int);ratio={s:int(v) for s,v in zip(S,x[len(use):]) if v}
    cols=[best[ks[u]] for u,v in zip(use,x[:len(use)]) for _ in range(v)]
    return ratio,cols
def build(inst,L,cols):
    H=int(inst.W/2)+2;right=np.zeros(H);out=[];used={};front=[]
    def lr(v):
        l=np.full(H,1e9);r=np.full(H,-1e9);b,t=prof(v[:,::-1]*[X/2,1],H)[::-1];return b,t
    rem=sorted(cols,key=lambda c:(-len(c[1]),c[0]))
    while rem:
        cand=[]
        for ci,c in enumerate(rem):
            pos=[];y=0;x=0;P=c[0]
            for r,i in enumerate(c[1]):
                if r:y+=c[2][r-1];x+=c[3][r-1]
                pos.append((i,x,y))
            for wrap in range(len(pos)):           # which offsets go left: rotate the wrap point
                qs=[(i,(xx-pos[wrap][1])%P if (xx-pos[wrap][1])%P<=P*.5 else (xx-pos[wrap][1])%P-P,yy) for i,xx,yy in pos]
                l=np.full(H,1e9);rr=np.full(H,-1e9)
                for i,xx,yy in qs:
                    a,b=lr(L[i][2]+[xx,yy]);l=np.minimum(l,a);rr=np.maximum(rr,b)
                dx=(right-l).max()+GAP;new=np.maximum(right,rr+dx);area=sum(L[i][1].area for i in c[1])
                cand.append((new.max()+.0*dx+np.maximum(new,0).mean()-area/inst.W*2,ci,dx,qs,new))
        _,ci,dx,qs,right=min(cand,key=lambda t:t[0]);rem.pop(ci)
        for i,xx,yy in qs:
            s,p,_,off=L[i];k=(s,p.id);used[k]=used.get(k,-1)+1
            out.append((s,p,xx+dx+off[0],yy+off[1]+.05,used[k]//p.quantity))
    return out
if __name__=='__main__':
    case,N,T,seed,dst=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
    t0=time.perf_counter();inst=load_instance(f'{sys.argv[6]}/finals_data/{case}.json');L=legs(inst);ratio,cols=plan(inst,L,N,seed);t1=time.perf_counter()
    sk=build(inst,L,cols);ids={};n=0
    for s in inst.sizes():
        for _ in range(ratio.get(s,0)):ids.setdefault(s,[]).append(n);n+=1
    sk=[make_placement(p,0,x,y,marker_id=0,set_id=ids[s][k]) for s,p,x,y,k in sk]
    LL=max(x for p in sk for x,_ in p.vertices)-min(x for p in sk for x,_ in p.vertices);la=sum(L[i][1].area for c in cols for i in c[1])
    print(case,ratio,'cols',[len(c[1]) for c in cols],'plan %.1fs build %.1fs'%(t1-t0,time.perf_counter()-t1),'legs only: %.0f mm, legs cover %.1f%%'%(LL,100*la/LL/inst.W),flush=True)
    only=replace(inst,pieces=tuple(l[1] for l in L));ck=check_one_marker(only,ratio,sk,'one_way',None,marker_id=0,spreads=[1]);print('legs valid:',ck.ok,str(getattr(ck,'violations',''))[:300])
    from finals_core.nesting.spyrrow_engine import NestResult
    big=lns.split_big(inst,ratio);real=lns.nest_marker;ef=lambda r:100*inst.ratio_area(ratio)/(r.length*inst.W)
    class K:pass
    def fake(i,rq,**k):
        if len(i.pieces)<len(inst.pieces):
            r=K();r.placements=sk;r.length=LL;return r
        return real(i,rq,**k)
    rq=NestRequest(ratio,'one_way',T,seed=seed,sep_mm=.04,workers=2,spyrrow_kwargs={"poly_simpl_tolerance":1e-4})
    a=real(inst,replace(rq,time_s=T+15));lns.nest_marker=fake;b=lns.nest_big_first(inst,rq)
    print('plain %.2f | columns %.2f |'%(ef(a),ef(b)),b.meta['big_first'],flush=True)
    json.dump(dict(case=case,ratio=ratio,sk=[p.vertices for p in sk],plain=[p.vertices for p in a.placements],col=[(p.piece_id,p.size,p.vertices) for p in b.placements],eta=(ef(a),ef(b))),open(dst,'w'))
