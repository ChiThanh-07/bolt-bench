"""arms.py CASE MODE SEED START_S ARM_S ARMS  - paired test of ways to go on from one stalled marker (4 threads)."""
import json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from finals_core.checker import check_solution
from finals_core.schema import Marker,Solution,load_instance
from finals_core.nesting.spyrrow_engine import NestRequest,nest_marker,continuable,NestError,check_marker_strict
from finals_core.nesting.finisher import finish_marker
from finals_core.nesting.fallback import BLPacker,get_shape
from finals_core.nesting import lns
from finals_core.schema import make_placement
from shapely.geometry import Polygon
case,mode,seed,START,ARM,arms=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),sys.argv[6].split(',')
inst=load_instance(f'finals_data/{case}.json')
sizes=inst.sizes(); ratio={s:0 for s in sizes}
for i in range(6): ratio[sizes[i%len(sizes)]]+=1
now=time.perf_counter; pool=ThreadPoolExecutor(2)
def lanes(reqs):
    def f(r):
        try: return nest_marker(I[0],r)
        except NestError as e: print('nesterr',str(e)[:100],flush=True)
    return [r for r in pool.map(f,reqs) if r]
I=[inst]
def fresh(t,s):
    return min(lanes([NestRequest(ratio,mode,t,seed=s+j) for j in (0,1)]),key=lambda r:r.length)
def cont(best,end,s,chunk=20):
    k=0
    while end-now()>4:
        t=min(chunk,end-now()-1)
        if end-now()-t<8: t=end-now()-1
        src=dict(continue_from=best) if continuable(best) else dict(warm_start=best.placements)
        rs=lanes([NestRequest(ratio,mode,t,seed=s+10*k+j,**src) for j in (0,1)]); k+=1
        rs=[r for r in rs if r.length<best.length-1e-6]
        if rs: best=min(rs,key=lambda r:r.length)
    return best
def mk(r): return Marker(1,dict(ratio),[1],[replace(p,marker_id=1) for p in r.placements])
def report(arm,m,wall,**kw):
    bad=check_marker_strict(inst,ratio,mode,m.placements)
    print('ROW '+json.dumps(dict(case=case,mode=mode,seed=seed,arm=arm,eta=100*inst.ratio_area(ratio)/(m.length*inst.W),L=m.length,valid=not bad,wall=round(wall,1),**kw)),flush=True)
def lane(j,t_sk,end,share,cut=.3):
    '''big pieces alone -> small ones into the holes, bottom-left -> engine on everything'''
    amax=max(p.area for p in inst.pieces); big={(p.size,p.id) for p in inst.pieces if p.area>=cut*amax}
    ib=replace(inst,pieces=tuple(p for p in inst.pieces if (p.size,p.id) in big))
    sk=nest_marker(ib,NestRequest(ratio,mode,t_sk,seed=100*seed+j)); pk=BLPacker(inst.W,0.03,deadline=now()+15)
    for p in sk.placements: pk.add(Polygon(p.vertices))
    sets={}; turned={}
    for q in sk.placements: sets.setdefault(q.size,set()).add(q.set_id); turned[q.set_id]=q.angle
    pls=list(sk.placements)
    for p,sid in sorted(((p,i) for p in inst.pieces if (p.size,p.id) not in big for i in sets.get(p.size,()) for _ in range(p.quantity)),key=lambda t:-t[0].area):
        angs=(0,) if mode=='one_way' else ((turned[sid],) if mode=='bundle_one_way' else (0,180))
        sh,x,y=pk.place([get_shape(p,a) for a in angs]); tx,ty=sh.tx_ty(x,y); pls.append(make_placement(p,sh.angle,tx,ty,marker_id=0,set_id=sid))
    pls.sort(key=lambda p:p.set_id); m=Marker(1,dict(ratio),[1],[replace(p,marker_id=1) for p in pls]); T=end-now()
    r=finish_marker(inst,m,mode,time_s=T,workers=2,seed=100*seed+j,explore_s=int(share*T))
    return r,round(sk.length),round(m.length),round(r.length)
t0=now(); b=fresh(START/2,100*seed); b=cont(b,t0+START,100*seed+50); base=mk(b); report('start',base,now()-t0,engine=b.engine)
for arm in arms:
    t0=now(); end=t0+ARM; info={}
    if arm=='cont':
        r=mk(cont(b,end-10,1000+100*seed)); r=finish_marker(inst,r,mode,time_s=max(3,end-now()),workers=4,seed=seed)
    elif arm=='fin':
        r=finish_marker(inst,base,mode,time_s=ARM,workers=4,seed=seed)
    elif arm.startswith('lns'):
        w=float(arm[3:] or 2400)
        r=lns.improve_marker(inst,base,mode,time_s=ARM,workers=4,seed=seed,window_mm=w)
        st=lns.improve_marker.last; info=dict(rounds=len(st['steps']),hits=sum(x['ok'] for x in st['steps']),error=st.get('error'),skips=sum('skip' in y for x in st['steps'] for y in x['info']))
    elif arm in ('lane2','ctrl2'):
        end=t0+START+ARM; rs=list(pool.map(lambda j:lane(j,.2*(START+ARM),end-10,.7,0 if arm=='ctrl2' else .3),(0,1))); r=min(rs,key=lambda q:q[0].length)[0]
        r=finish_marker(inst,r,mode,time_s=max(3,end-now()),workers=4,seed=seed); info=dict(lanes=[q[1:] for q in rs])
    elif arm=='skel':
        end=t0+START+ARM; amax=max(p.area for p in inst.pieces); big={(p.size,p.id) for p in inst.pieces if p.area>=cut*amax}
        I[0]=replace(inst,pieces=tuple(p for p in inst.pieces if (p.size,p.id) in big))
        sk=fresh(20,100*seed); sk=cont(sk,t0+45,100*seed+50); I[0]=inst
        pk=BLPacker(inst.W,0.03,deadline=now()+20)
        for p in sk.placements: pk.add(Polygon(p.vertices))
        out=[]; sid=0; base_set={}; 
        for s in sorted({p.size for p in sk.placements},key=lambda s:min(q.set_id for q in sk.placements if q.size==s)): base_set[s]=sorted({q.set_id for q in sk.placements if q.size==s})
        small=[(p,sid) for p in inst.pieces if (p.size,p.id) not in big for sid in base_set.get(p.size,[]) for _ in range(p.quantity)]
        small.sort(key=lambda t:-t[0].area)
        turned={q.set_id:q.angle for q in sk.placements}
        for p,sid in small:
            angs=(0,) if mode=='one_way' else ((turned[sid],) if mode=='bundle_one_way' else (0,180))
            sh,x,y=pk.place([get_shape(p,a) for a in angs]); tx,ty=sh.tx_ty(x,y); out.append(make_placement(p,sh.angle,tx,ty,marker_id=0,set_id=sid))
        pls=sorted(list(sk.placements)+out,key=lambda p:p.set_id); L0=max(x for p in pls for x,_ in p.vertices); info=dict(big_eta=100*sk.efficiency,big_L=sk.length,filled_L=L0,fill_wall=round(now()-t0,1))
        m0=Marker(1,dict(ratio),[1],[replace(p,marker_id=1) for p in pls])
        r=finish_marker(inst,m0,mode,time_s=end-now(),workers=4,seed=seed,chunk_s=30,explore_s=18); f=finish_marker.last; info.update(error=f.get('error') or f.get('why'),steps=[round(x['length']) for x in f['steps']])
    report(arm,r,now()-t0,**info)
os._exit(0)
