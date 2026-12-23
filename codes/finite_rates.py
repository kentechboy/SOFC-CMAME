"""Profile activity with the thermal and background terms held at their complete-cracking estimates."""
from estimate import inputs,samples,base,counter,np,threadpool_limits,least_squares,run as estimate
from pathlib import Path
import csv
def run():
    estimates=estimate()
    data=[samples(r) for r in inputs if r['role']=='ammonia']
    results={}
    for name,module in [('original',base),('countertransport',counter)]:
        p=np.array(estimates[name]['ammonia']['parameters'])
        profiles=[]
        for logk in np.arange(-4.,4.01,.5):
            p[7]=logk
            row=dict(log_activity=logk)
            try:
                pieces=[]
                for c in data:
                    v,f=module.voltage(p,c['T'],'NH3',c['Q'],c['j'],elements=32,complete=False,return_fields=True)
                    temp=f['temperature_K']
                    j0=np.exp(p[0]-p[1]*1e5/base.R*(1/temp-1/base.TREF))
                    pieces.append((temp,c['j']/(2*j0),v-c['v']))
                t,u,err=[np.concatenate(x) for x in zip(*pieces)]
                def fun(x):
                    return err+base.R*t/base.F*(np.arcsinh(u*np.exp(-p[8]))-np.arcsinh(u*np.exp(-x[0])))+(p[9]-x[1])+(p[10]-x[2])*(t-base.TREF)/100.
                fits=[least_squares(fun,start,bounds=(base.LOWER[8:11],base.UPPER[8:11]),x_scale='jac',ftol=1e-9,xtol=1e-9,gtol=1e-9) for start in [p[8:11],base.INITIAL[8:11]]]
                best=min([f for f in fits if f.success],key=lambda f:f.cost)
                candidate=p.copy();candidate[8:11]=best.x
                row.update(success=True,rmse_mV=float(1000*np.sqrt(np.mean(best.fun**2))),parameters=candidate.tolist())
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:row.update(success=False,reason=str(exc))
            profiles.append(row)
            print(name,logk,row.get('rmse_mV',row.get('reason')),flush=True)
        best=min((r for r in profiles if r['success']),key=lambda r:r['rmse_mV'])
        pars=np.array(best['parameters'])
        errs=np.concatenate([module.voltage(pars,c['T'],'NH3',c['Q'],c['j'],elements=32,complete=False)-c['v'] for c in data])
        np.testing.assert_allclose(1000*np.sqrt(np.mean(errs**2)),best['rmse_mV'],atol=1e-8)
        results[name]=dict(selected=best,profile=profiles)
    out=Path(__file__).resolve().parents[1]/'output'
    out.mkdir(exist_ok=True)
    with (out/'refitted_profiles.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','index','value'])
        for name,data in results.items():
            for i,v in enumerate(data['selected']['parameters']):
                writer.writerow([name,i,v])
    with (out/'activity_scan.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','log_activity','success','rmse_mV','reason'])
        for name,data in results.items():
            for r in data['profile']:
                writer.writerow([name,r['log_activity'],r['success'],r.get('rmse_mV'),r.get('reason')])
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
