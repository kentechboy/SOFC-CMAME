"""Check the archived sweeps, voltage intervals and finite-volume results in a working copy."""

import runpy
import sys

import pandas as pd

import check_joint as cj
import check_box as cb
import history_test as ht
import history_bounds as hb
import plateau_bounds as pb
import plateau_test as pt
from crossings import crossings
from profiles import NUMERICAL, profiles

root = NUMERICAL
names = (
    "plateau_box",
    "history_gains",
    "history_box",
    "history_margin",
    "plateau_gains",
    "sharpness",
)


def ref(n):
    return (root / f"{n}.csv").read_bytes().replace(b"\r\n", b"\n")


def read(nm):
    suffix = ".csv.gz" if nm in ("joint_cover", "box_cover") else ".csv"
    return pd.read_csv(root / f"{nm}{suffix}", float_precision="round_trip")


def exact(n, values):
    pd.testing.assert_frame_equal(read(n), values, check_dtype=False, check_exact=True)
    print("Reconstructed", n, len(values))


def _check_sweeps():
    assert __debug__ and cj.HERE.resolve() == root
    assert profiles(str) == cb.DATA
    folder = root.parent / "experimental"
    sweeps = pd.read_csv(root / "transfer_sweeps.csv")
    assert sorted(path.name for path in folder.glob("cell5*csv")) == sorted(sweeps.file.unique())
    print("Checked parameter input and sweep list")
    for name, samples in sweeps.groupby("file"):
        ramp = pd.read_csv(folder / name).to_numpy()
        samples = samples.sort_values("index")
        assert len(samples) == 101 and (samples.flow != 60).all()
        observed = crossings(ramp[:, 2], ramp[:, 0], samples.j.to_numpy())
        first = [hit["first_V"] for hit in observed]
        assert max(abs(samples["first"].to_numpy() - first)) < 1e-12
        print("Checked first crossings", name, len(observed))


def _check_feeds():
    joint = read("joint_cover")
    assert len(joint.query("q0<q1")) * 20 == 627160
    tables = cj.check(joint)
    for name, table in zip(("joint_bands", "joint_summary", "joint_fixed"), tables):
        exact(name, table)
    bands = tables[0]
    shared = bands.hi - bands.lo
    plain = bands.plain_hi - bands.plain_lo
    assert len(shared) == 3520 and (shared < plain).all()
    print("width medians", plain.median(), shared.median())

    boxes = read("box_cover")
    assert len(boxes.query("q0<q1")) * 40 == 864000
    tables = cb.optimize(boxes, read("box_refined"))
    for name, table in zip(("box_bands", "box_summary"), tables):
        exact(name, table)
    print(tables[1][["model", "temp", "pct", "all_lo", "all_hi"]])


def _check_history(saved):
    ht.evaluate()
    hb.five_feeds()
    pb.continuous_box()
    hb.box_test()
    pt.calibration()

    import sharpness

    runpy.run_path(sharpness.__file__, run_name="__main__")
    for name in names:
        assert saved[name] == ref(name), name
        print("Reproduced", name, len(read(name)))

    nominal = read("history_box").query("d==5786 and pct==99")
    assert (nominal.upper == 90).all() and (nominal.pass_margin > 0).all() and len(nominal) == 120
    print("Verified 90 sccm margins in mV", nominal.groupby("mode").pass_margin.min() / 1e8)
    coupled = read("verified_coupled")
    assert len(coupled) == 280 and coupled.supply.min() == 28821881
    assert read("box_cover").hmin.min() == 13097327
    print("Hydrogen checks", len(coupled), coupled.supply.min() / 1e9)


def _check_fluxes():
    import flint
    from threadpoolctl import threadpool_limits

    import fv_certificate as cert
    import fv_one_step as step

    print("Analysis directory", cert.HERE)
    print(
        "Python",
        sys.version.split()[0],
        "pandas",
        pd.__version__,
        "python-flint",
        flint.__version__,
    )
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
            row = table.iloc[i]
            # Arb needs native Python scalars for the dispersion endpoints.
            box = tuple((row[f"{s}0"].item(), row[f"{s}1"].item()) for s in "anhw")
            job = (row.model, int(row.temp), box, (float(row.q0), float(row.q1)))
            result = cert.run(job)
            assert result == row.tolist(), (i, result, row.tolist())
            print(
                "Box",
                i,
                "w1",
                type(row.w1).__name__,
                "to",
                type(box[-1][1]).__name__,
                "all columns matched, stop/field/faces/interpolation/total",
                result[-5:],
            )
        jobs = list(step.tests(table))
        assert len(jobs) == len(points)
        for i in sorted(cases):
            result = step.one(*jobs[i])
            assert result == points.iloc[i].tolist(), (i, result, points.iloc[i].tolist())
            print("One-step row", i, "all columns matched")
    print("PASS. Recomputed 5 certificate rows and 4 one-step rows. Row numbers are zero-based.")


_check_sweeps()
# The history and sharpness scripts overwrite these tables in the working copy.
saved = {name: ref(name) for name in names}
_check_feeds()
_check_history(saved)
_check_fluxes()
