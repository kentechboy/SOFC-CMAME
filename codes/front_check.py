"""Check numerical front brackets independently of the nonlinear stop."""
import pandas as pd
from pathlib import Path
from depletion import designed,solve,errors

from profiles import NUMERICAL
here = NUMERICAL
def check():
    totals=[]
    for row in pd.read_csv(here/'exact_front.csv').dropna(subset=['front']).itertuples():
        p,u=designed(row.alpha,row.dispersion,row.front)
        v,info=solve(p,row.N)
        for n in (64,128,256,512):
            e=errors(p,v,row.N,u,order=n)
            in_channel=e['right']<=1.
            if in_channel:assert e['left']<=row.front<=e['right']
            totals.append((row.front,row.alpha,row.dispersion,row.N,n,info['end'],in_channel,e['point_gap'],e['left'],e['right']))
    df=pd.DataFrame(totals,columns='front alpha dispersion N order stop in_channel gap left right'.split())
    print(df.groupby('order').agg({'in_channel':'sum','gap':'max'}))
    print(df[df.order==64].stop.value_counts())
    df.to_csv(here/'front_check.csv',index=False)
if __name__=='__main__':check()
