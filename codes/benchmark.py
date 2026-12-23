"""Regenerate exact-front tests, nonlinear comparisons and screening study."""
import platform,sys
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
from scipy.interpolate import BSpline
from depletion import designed,physical,source,finite_volume,solve,errors,barrier,basis
from spatial import reference
from cell_precracking_r16 import first_span_limit,TREF
from profiles import NUMERICAL, profiles
H = NUMERICAL
params = profiles()
p=params['original']['selected']['parameters']

def manufactured():
    rows=[]
    for a in [.4,.69,.8]:
        for d in [.005,.05]:
            for f in [.217,.483,.821,None]:
                P,exact=designed(a,d,f)
                for n in (32,64,128):
                    v,info=solve(P,n)
                    e=errors(P,v,n,exact)
                    e2=errors(P,v,n,exact,32)
                    rows.append(dict(alpha=a,dispersion=d,front=f,N=n,**info,**e,
                        estimate32=e2['estimate'],left32=e2['left'],right32=e2['right'],
                        bracketed=(e['left']<=f<=e['right']<=1) if f else e['left']==1,
                        width=e['right']-e['left'] if f else np.nan))
    data=pd.DataFrame(rows)
    data.to_csv(H/'exact_front.csv',index=False)
    print(data.groupby('N')[['sup','estimate','width','inventory']].max(),flush=True)
    print('Bracket checks',data.bracketed.sum(),len(data),flush=True)

def inventory():
    rows=[]
    for delta in [.005,.01,.02,.05]:
        for flow in [10,20,50,100,200]:
            for logk in [1.5,2.,2.5,3.,3.5]:
                z=p.copy();z[7]=logk
                P=physical(z,flow,.3,delta)
                for N in range(4,65):
                    y=1/(1+4*N*delta)
                    cheap=first_span_limit(flow/100,TREF,logk,p[11],N,delta)/(flow/100)
                    def total(order):
                        t,w=rules[order]
                        return w@source(P,t/N,y*(1-t)**4)[0]/N
                    rows.append(dict(delta=delta,flow=flow,logk=logk,N=N,cheap=cheap,sharp=total(16),check=total(64)))
    df=pd.DataFrame(rows)
    df.to_csv(H/'inlet_test.csv',index=False)
    print('infeasible',sum(df.sharp>1),sum(df.cheap>1),sum((df.sharp>1)!=(df.check>1)),flush=True)

def loaded():
    rows=[];records=[];rng=np.random.default_rng(12016)
    for Q in (10,20,50,100,200):
        P=physical(p,Q,.3)
        initial,_=solve(P,128)
        shape=BSpline(initial.t,(1-initial.c)*Q/100,4)
        trials=[]
        ref,reg,tol=reference(TREF,Q/100,.3,p,shape,trials)
        records.extend(dict(flow=Q,**r) for r in trials)
        def exact(x):return ref.sol(x)[0]*100/Q
        def flux(x):
            z=ref.sol(x)
            return (z[0]-.01*z[1])*100/Q
        jobs=[(m,N) for m in ('full','reduced') for N in (32,64,128)]
        jobs+=[('volume',N) for N in [32,64,128,256,512,1024,2048,4096]]
        cases={}
        for method,N in jobs:
            t0=perf_counter()
            try:
                if method=='volume':
                    x,u,F,it=finite_volume(P,N)
                    faces=np.r_[0.,(x[1:]+x[:-1])/2,1.]
                    sup=np.max(abs(u-exact(x)))
                    ef=np.max(abs(F-flux(faces)))
                    meta=dict(variables=N+1,iterations=it,sup=sup,balance=abs(u[-1]-1+np.trapezoid(source(P,x,u)[0],x)))
                else:
                    v,info=solve(P,N,method=='reduced')
                    x=np.linspace(0,1,16385)
                    ef=np.max(abs(v(x)-.01*v(x,1)-flux(x)))
                    meta={**info,**errors(P,v,N,exact)}
                cases[method,N]=dict(flow=Q,method=method,N=N,**meta,flux_error=ef)
            except (RuntimeError,ValueError) as exc:
                rows.append(dict(flow=Q,method=method,N=N,error=str(exc),elapsed=perf_counter()-t0))
        for repeat in range(5):
            rng.shuffle(jobs)
            for method,N in jobs:
                if (method,N) not in cases:continue
                start=perf_counter()
                if method=='volume':finite_volume(P,N)
                else:solve(P,N,method=='reduced')
                rows.append(dict(**cases[method,N],repeat=repeat,ms=(perf_counter()-start)*1000))
        pd.DataFrame(rows).to_csv(H/'matched_cost.csv',index=False)
        pd.DataFrame(records).to_csv(H/'reference_runs.csv',index=False)
        print('benchmarked',Q,flush=True)
if __name__=='__main__':
    rules={}
    for n in (16,64):
        t,w=np.polynomial.legendre.leggauss(n);rules[n]=((t+1)/2,w/2)
    with threadpool_limits(limits=1):
        print(platform.processor(),[(p['internal_api'],p['version'],p.get('architecture')) for p in threadpool_info()],flush=True)
        inventory();manufactured();loaded()
