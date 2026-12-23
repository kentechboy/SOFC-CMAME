"""Run in a new extraction with Python 3.12 and the specified dependencies."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
import check_joint as cj,check_box as cb,history_test as ht,history_bounds as hb,plateau_bounds as pb,plateau_test as pt
from crossings import crossings
from profiles import NUMERICAL, profiles
root = NUMERICAL
assert __debug__ and cj.HERE.resolve()==root
assert profiles(str) == cb.DATA
assert sorted(f.name for f in (root.parent/'experimental').glob('cell5*csv')) == sorted(pd.read_csv(root/'transfer_sweeps.csv').file.unique())
print('Checked parameter input and sweep list')
for name,g in pd.read_csv(root/'transfer_sweeps.csv').groupby('file'):
 r=pd.read_csv(root.parent/'experimental'/name).to_numpy()
 g=g.sort_values('index')
 assert len(g)==101 and (g.flow!=60).all()
 obs=crossings(r[:,2],r[:,0],g.j.to_numpy())
 assert max(abs(g['first'].to_numpy()-[x['first_V'] for x in obs]))<1e-12
 print('Checked first crossings',name,len(obs))
names=('plateau_box','history_gains','history_box','history_margin','plateau_gains','sharpness')
def ref(n):return (root/(n+'.csv')).read_bytes().replace(b'\r\n',b'\n')
saved={n:ref(n) for n in names}
def read(nm):
 suffix='.csv.gz' if nm in ('joint_cover','box_cover') else '.csv'
 return pd.read_csv(root/(nm+suffix),float_precision='round_trip')
def exact(n,values):
 pd.testing.assert_frame_equal(read(n),values,check_dtype=False,check_exact=True)
 print('Reconstructed',n,len(values))
data=read('joint_cover')
assert len(data.query('q0<q1'))*20==627160
out=cj.check(data)
for title,v in zip(['joint_bands','joint_summary','joint_fixed'],out):exact(title,v)
df=out[0]
same,plain=df.hi-df.lo,df.plain_hi-df.plain_lo
assert len(same)==3520 and (same<plain).all()
print('width medians',plain.median(),same.median())
data=read('box_cover')
assert len(data.query('q0<q1'))*40==864000
out=cb.optimize(data,read('box_refined'))
for title,v in zip(['box_bands','box_summary'],out):exact(title,v)
print(out[1][['model','temp','pct','all_lo','all_hi']])
ht.evaluate()
hb.five_feeds()
pb.continuous_box()
hb.box_test()

pt.calibration()
import sharpness,runpy
runpy.run_path(sharpness.__file__,run_name='__main__')
for n in names:
 assert saved[n]==ref(n),n
 print('Reproduced',n,len(read(n)))
nominal=read('history_box').query('d==5786 and pct==99')
assert (nominal.upper==90).all() and (nominal.pass_margin>0).all() and len(nominal)==120
print('Verified 90 sccm margins in mV',nominal.groupby('mode').pass_margin.min()/1e8)
v=read('verified_coupled')
assert len(v)==280 and v.supply.min()==28821881
assert read('box_cover').hmin.min()==13097327
print('Hydrogen checks',len(v),v.supply.min()/1e9)
import flint
from threadpoolctl import threadpool_limits
import fv_certificate as cert
import fv_one_step as step

print("Analysis directory", cert.HERE)
print("Python", sys.version.split()[0], "pandas", pd.__version__, "python-flint", flint.__version__)
table = pd.read_csv(cert.HERE / "fv_certificate.csv")
points = pd.read_csv(cert.HERE / "fv_one_step.csv")
cert.validate(table)
print("Bisection coverage passed for", len(table), "archived boxes")
boxes = {table[name].idxmax() for name in ("field", "total", "interpolation", "faces")}
boxes.add(table.stop.idxmin())
cases = {points[name].idxmax() for name in ("dist_hi", "B", "residual")}
cases.add(points.loc[points.set == "inside", "upper"].idxmax())
assert (len(boxes), len(cases)) == (5, 4)
with threadpool_limits(limits=1):
    for i in sorted(boxes):
        x = table.iloc[i]
        # .item() converts the pandas row's NumPy scalars to native Python numbers.
        box = tuple((x[s + "0"].item(), x[s + "1"].item()) for s in "anhw")
        job = (x.model, int(x.temp), box, (float(x.q0), float(x.q1)))
        result = cert.run(job)
        assert result == x.tolist(), (i, result, x.tolist())
        print("Box", i, "w1", type(x.w1).__name__, "to", type(box[-1][1]).__name__,
              "all columns matched, stop/field/faces/interpolation/total", result[-5:])
    jobs = list(step.tests(table))
    assert len(jobs) == len(points)
    for i in sorted(cases):
        result = step.one(*jobs[i])
        assert result == points.iloc[i].tolist(), (i, result, points.iloc[i].tolist())
        print("One-step row", i, "all columns matched")
print("PASS. Recomputed 5 certificate rows and 4 one-step rows. Row numbers are zero-based.")
