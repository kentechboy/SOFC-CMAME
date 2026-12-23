"""Acquisition-order LSV phases and all voltage crossings at a requested load."""
from pathlib import Path
import numpy as np,pandas as pd
GRID=np.linspace(.15,.40,101);FLOWS=np.array([10.,20.,50.,100.,200.])
def crossings(j,v,grid=GRID):
    j=np.asarray(j,float);v=np.asarray(v,float);output=[]
    for target in grid:
        hits=[]
        for k,(left,right) in enumerate(zip(j[:-1],j[1:])):
            if left==right:
                if target==left:hits.extend(((float(k),float(v[k])),(float(k+1),float(v[k+1]))))
            elif min(left,right)<=target<=max(left,right):
                w=(target-left)/(right-left);hits.append((k+w,float(v[k]+w*(v[k+1]-v[k]))))
        unique=[]
        for pos,value in hits:
            if not unique or abs(pos-unique[-1][0])>1e-10:unique.append((pos,value))
        if not unique:raise ValueError(f'No acquisition crossing at current {target}')
        values=np.array([x[1] for x in unique]);output.append(dict(current_A_cm2=float(target),lower_V=float(values.min()),upper_V=float(values.max()),first_V=float(values[0]),last_V=float(values[-1]),crossings=len(unique),positions=[x[0] for x in unique],voltages=values.tolist()))
    return output

def margins(lower,upper,eta):
    lower=np.asarray(lower);upper=np.asarray(upper)
    assert np.all(lower>0) and np.all(upper>=lower)
    a=np.array([lower[i]-eta*np.max(np.delete(upper,i)) for i in range(len(lower))])
    b=np.array([upper[i]-eta*np.max(np.delete(lower,i)) for i in range(len(lower))])
    unique=[i for i in range(len(lower)) if a[i]>=0 and np.all(b[:i]<0)]
    return a,b,unique[0] if unique else None

def score_choice(lower,upper,chosen,eta):
    a,b,minimum=margins(lower,upper,eta);i=int(chosen)
    return dict(guaranteed=bool(a[i]>=0),definite_failure=bool(b[i]<0),ambiguous=bool(a[i]<0 and b[i]>=0),worst_retained_ratio=float(lower[i]/max(lower[i],max(np.delete(upper,i)))),minimum_certified=minimum is not None,minimum_index=minimum,exact_certified=minimum==i if minimum is not None else None,excess_on_certified_sccm=max(0.,FLOWS[i]-FLOWS[minimum]) if minimum is not None else None)

