import fv_certificate as fc
from threadpoolctl import threadpool_limits
from multiprocessing import Pool
import pandas as pd,numpy as np
from pathlib import Path
from flint import ctx
D=fc.HERE
def check(row):
    ctx.prec=160
    name,t,a,b,n,m,h,r,w,s,q0,q1,stop,ef,ff,ip,total=row
    l,fn=fc.envelope(name,t,((a,b),(n,m),(h,r),(w,s)),q0,q1)
    assert l==stop
    alt=fn(fc.mesh(stop))
    return alt
if __name__=='__main__':
 d=pd.read_csv(fc.HERE/'fv_certificate.csv')
 fc.validate(d)
 print('Validated',len(d))
 data=[]
 with Pool(6,initializer=threadpool_limits,initargs=(1,)) as pool:
    for row in pool.imap(check,d.itertuples(index=False,name=None)):
        data.append(row)
        if len(data)%500==0:print(len(data),max(y[-1] for y in data),flush=True)
 x=d.copy()
 x.iloc[:,-4:]=np.array(data)
 fc.validate(x)
 x.to_csv(D/'extra160.csv',index=False)
 print((x.iloc[:,-4:]-d.iloc[:,-4:]).abs().agg(['max','sum']))

 assert x.equals(d)
 print("All 160-bit rows agree.")
