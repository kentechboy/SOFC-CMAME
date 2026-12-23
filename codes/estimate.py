"""Estimate from the declared training sweeps only. No archived parameter vector is read."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import cell_interface_r17 as counter
base=counter.reactor
D=Path(__file__).resolve().parents[1]/'data'/'experimental'/'calibration'
with (D/'training.csv').open(newline='') as stream:
    inputs=list(csv.DictReader(stream))
    for r in inputs:
        r['temperature_C']=int(r['temperature_C'])
        r['flow_sccm']=int(r['flow_sccm'])
def load(r):
    f=D/r['file']
    z=base.load_curve(f)
    assert len(z)==len(f.read_text(encoding='utf8').strip().splitlines())-1
    return z
def samples(r):
    z=load(r)
    eligible=z[(z.current_density_A_cm2>0)&(z.voltage_V>=.2)]
    s=eligible.iloc[np.linspace(0,len(eligible)-1,13).round().astype(int)]
    assert len(s.index.unique())==13
    return dict(file=r['file'],T=r['temperature_C']+273.15,Q=r['flow_sccm'],fuel=r['fuel'],
        data_rows=(s.index+1).tolist(),j=s.current_density_A_cm2.to_numpy(),v=s.voltage_V.to_numpy())
def fit(module,p,ix,data,starts,complete):
    def errors(x):
        v=p.copy()
        v[ix]=x
        return np.concatenate([module.voltage(v,r['T'],r['fuel'],r['Q'],r['j'],elements=32,complete=complete)-r['v'] for r in data])
    trials=[]
    def loss(x):
        try:return errors(x)
        except (ValueError,RuntimeError,np.linalg.LinAlgError):return np.full(13*len(data),5.)
    for x in starts:
        res=least_squares(loss,x,bounds=(base.LOWER[ix],base.UPPER[ix]),max_nfev=500,
                          x_scale='jac',ftol=1e-9,xtol=1e-9,gtol=1e-9)
        try:rmse=float(1000*np.sqrt(np.mean(errors(res.x)**2)))
        except (ValueError,RuntimeError,np.linalg.LinAlgError):rmse=None
        trials.append(dict(start=x.tolist(),x=res.x.tolist(),success=bool(res.success),
                           message=res.message,rmse_mV=rmse,nfev=res.nfev))
    good=[t for t in trials if t['success'] and t['rmse_mV'] is not None]
    if not good:raise RuntimeError(str(trials))
    best=min(good,key=lambda t:t['rmse_mV'])
    p[ix]=best['x']
    return dict(parameters=p.tolist(),rmse_mV=best['rmse_mV'],trials=trials)
def run():
    h=[samples(r) for r in inputs if r['role']=='hydrogen']
    a=[samples(r) for r in inputs if r['role']=='ammonia']
    assert len(h)==24 and len(a)==5
    assert {round(r['T']-273.15,6) for r in h}=={550,600,650,750,800,850}
    assert all(r['T']!=1073.15 for r in a)
    results={'training':[{k:v for k,v in r.items() if k not in ('j','v')} for r in h+a]}
    for name,module in [('original',base),('countertransport',counter)]:
        p=base.INITIAL.copy()
        hfit=fit(module,p,np.arange(7),h,[p[:7].copy(),np.array([-2.,1.,-1.,.8,.03,0.,np.log(50.)])],True)
        p[7]=0.
        afit=fit(module,p,np.arange(8,13),a,[p[8:].copy(),np.array([1.,.1,0.,10.,np.log(.01)])],True)
        results[name]=dict(hydrogen=hfit,ammonia=afit)
        print(name,hfit['rmse_mV'],afit['rmse_mV'],p,flush=True)
    return results
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
