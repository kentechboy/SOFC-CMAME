"""Adaptive bisection driven only by the computed cumulative defect."""
from comparison import (np,pd,threadpool_limits,perf_counter_ns,H,p,physical,FLOWS,
                        diagnostics,reference_chem,compute,errors)
from depletion import finite_volume

def refine(P,method,target,pad):
    x = np.linspace(0.,1.,33)
    pilot = finite_volume(P,128)[:2]
    records = []
    for level in range(21):
        v,info,u,F = compute(P,method,len(x)-1,0,mesh=x,pilot=pilot)
        estimate,net,local = diagnostics(P,v,True)
        records.append(dict(level=level,N=len(x)-1,**info,mass_error=net,
                            hmin=min(np.diff(x)),hmax=max(np.diff(x)),indicator=estimate))
        if estimate<target or level==20: break
        mids = (x[:-1]+x[1:])/2
        marked = local>=.5*max(local)
        if pad:
            marked = np.convolve(marked,np.ones(2*pad+1),'same')>0
        x = np.sort(np.r_[x,mids[marked]])
    return records,v,u,F

def main(reps):
    rows,times=[],[]
    jobs=[]
    for q in FLOWS:
        P = physical(p,q,.30)
        ref = reference_chem(P,q)
        for method in ('spline','FV4'):
            for target,pad in ((.001,0),(.0001,0),(.001,4),(.0001,4)):
                jobs.append((q,method,target,pad))
                records,v,u,F = refine(P,method,target,pad)
                records[-1].update(errors(ref,P,v,u,F))
                records[-1]['finer_indicator'] = diagnostics(P,v,count=64)[0]
                rows.extend(dict(flow=q,method=method,target=target,pad=pad,**row) for row in records)
                last=records[-1]
                print(q,method,target,pad,len(records),last['N'],last['variables'],last['end'],
                      '%.3g %.3g %.3g'%(last['indicator'],last['u32768'],last['J32768']),flush=True)
    if not reps:return
    rng=np.random.default_rng(1742)
    for rep in range(reps):
        rng.shuffle(jobs)
        for q,method,target,pad in jobs:
            P=physical(p,q,.30)
            t=perf_counter_ns()
            rec=refine(P,method,target,pad)[0]
            ms=(perf_counter_ns()-t)/1e6
            times.append(dict(flow=q,method=method,target=target,pad=pad,rep=rep,total_ms=ms,
                              levels=len(rec),N=rec[-1]['N']))
    pd.DataFrame(rows).to_csv(H/'refine.csv',index=False)
    pd.DataFrame(times).to_csv(H/'refine_times.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):main(7)
