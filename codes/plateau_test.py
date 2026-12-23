"""Two adjacent voltage gains on cell 5 at 800 C. All voltage data below in mV."""

from itertools import product

import numpy as np
import pandas as pd

from plateau_bounds import HERE, COEF, NAME, S, experiment, current, shift

q = np.array([10, 20, 50, 100, 200])
a = q / 100
j = np.arange(60, 161)[:, None] / 400
t = j - 0.275
s = 1000 * float(S)
X = np.stack(np.broadcast_arrays(1.0, -t, -a), axis=-1)
obs = pd.read_csv(HERE / "transfer_sweeps.csv").query("cell==5 and temp==800")


def ramp(key):
    return 1000 * obs[~obs.alt].pivot(index="index", columns="flow", values=key)[q].to_numpy()


y = ramp("first")
r = pd.read_csv(HERE / "steady_predictions.csv").query(
    'method=="countertransport finite" and elements==128'
)
base = 1000 * r.pivot(index="j", columns="flow", values="voltage_V")[q].to_numpy()
old = base + 12.723 - 132.518 * t - 9.989 / a


def fit(pair, train=slice(None), Y=y, scale=s):
    cols = [list(q).index(f) for f in pair]
    z = X[train][:, cols].reshape(-1, 3)
    rhs = (Y - base - scale * np.log(a))[train][:, cols].ravel()
    return np.rint(1000 * np.linalg.lstsq(z, rhs, rcond=None)[0]).astype(int)


def predict(c, scale=s):
    return base + X @ c / 1000 + scale * np.log(a)


def gains(v):
    return np.diff(v[:, 2:], axis=1)


def rms(e):
    return np.sqrt((e**2).mean(axis=0))


def calibration():
    primary = (20, 200)
    assert tuple(fit(primary)) == COEF
    assert (obs[obs.flow.isin([20, 50, 100])]["count"] == 1).all()
    earlier = y.copy()
    earlier[:, 3] = 1000 * obs[obs.alt].sort_values("index")["first"].to_numpy()
    curves = {"sweep": y, "earlier": earlier, "C": base, "L": old, "P": predict(COEF)}
    # Only 200 has multiple crossings among the flows used for calibration.
    ii = np.flatnonzero(ramp("low")[:, 4] != ramp("high")[:, 4])
    assert len(ii) == 4
    bounds = np.array([[44, 110, 34.1], [45.2, 133, 34.9]])
    for pair in [primary, (20, 100), (50, 200)]:
        pars = []
        for tags in product((0, 1), repeat=len(ii)):
            z = y.copy()
            z[ii, 4] = np.where(tags, ramp("high")[ii, 4], ramp("low")[ii, 4])
            pars.append(fit(pair, Y=z))
        co = np.array(pars) / 1000
        assert (bounds[0] <= co).all() and (co <= bounds[1]).all()
        print(pair, "first and extrema", fit(pair), co.min(0), co.max(0))
        if pair != primary:
            curves[f"pair{pair[0]}_{pair[1]}"] = predict(fit(pair))
    cv = np.empty_like(y)
    for block in np.array_split(np.arange(len(j)), 5):
        idx = np.setdiff1d(np.arange(len(j)), block)
        cv[block] = predict(fit(primary, idx))[block]
    curves["blocked"] = cv
    for k in (0.9, 1.1):
        print(
            "Scale",
            k,
            "gain RMSE",
            rms(gains(predict(fit(primary, scale=k * s), k * s)) - gains(y)),
        )
    # Estimating the curvature needs a third feed. These checks reuse observations.
    design = np.concatenate([X, np.broadcast_to(np.log(a), y.shape)[:, :, None]], axis=2)
    for i in (2, 3):
        mask = [1, i, 4]
        c = np.linalg.lstsq(
            design[:, mask].reshape(-1, 4), (y - base)[:, mask].ravel(), rcond=None
        )[0]
        print("Additional feed", q[i], "log coefficient", c[-1])
    out = {"j": j[:, 0]}
    for label, v in curves.items():
        g = gains(v)
        out[label + "_50_100"], out[label + "_100_200"] = g.T
        print(label, "gains", g[[0, 60, 100]].round(5).tolist())
        print(
            "RMSE main",
            rms(g - gains(y)),
            "earlier",
            rms(g - gains(earlier)),
            "voltage",
            rms(v - y),
            "negative second gain",
            sum(g[:, 1] < 0),
        )
    assert (rms(gains(curves["P"]) - gains(y)) < rms(gains(old) - gains(y))).all()
    assert (rms(gains(cv) - gains(y)) < rms(gains(old) - gains(y))).all()
    pd.DataFrame(out).to_csv(HERE / "plateau_gains.csv", index=False, float_format="%.8f")


def physics():
    # Raw real-axis intercept and last six low-frequency observations, without fitting a circuit.
    spectra = pd.concat(
        [
            pd.read_csv(HERE.parent / "experimental" / k)
            for k in ["impedance800.csv", "impedance800_200.csv"]
        ]
    )
    for bias, g in spectra.groupby("bias_V"):
        Z = []
        for f in [100, 200]:
            freq, r, x = g[g.flow == f].to_numpy()[:, 2:].T
            assert len(freq) == 43 and (np.diff(freq) < 0).all()
            (i,) = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0) & (freq[1:] >= 1000))
            intercept = r[i] - x[i] * (r[i + 1] - r[i]) / (x[i + 1] - x[i])
            Z.append([intercept, r[-1], r[-1] - intercept])
            print(bias, f, "last six real parts, range in mOhm", np.ptp(r[-6:]) * 1000)
        print("Bias", bias, "changes in HF, LF, span (mOhm)", 1000 * np.diff(Z, axis=0))
    point, enclose = experiment(NAME, 800, (1, 1, 1), 60, 1024)
    v = [point(f) for f in (100, 200)]
    z = np.array([enclose(x, x, terms=True) for x in v]).reshape(2, 3, 2)
    print("At 0.30, 100 to 200, total, H, steam (mV)", (z[1] - z[0, :, ::-1]) / 1e6)
    print("Log increment and linear penalties", s * np.log(2), COEF[2] / 2000, COEF[2] / 1000)


def five_feeds():
    g = pd.read_csv(HERE / "voltage_grid.csv").query("model==@NAME and temp==800")
    g = g.sort_values(["rn", "rh", "rw", "index", "flow"])
    assert np.array_equal(g.flow, np.tile(q, 1111))
    assert np.array_equal(g["index"], np.tile(np.repeat(np.arange(101), 5), 11))
    z = np.array([[shift(f, f, current(i)) for f in q] for i in range(101)])
    lo = g.lo.to_numpy().reshape(11, 101, 5) + z[:, :, 0]
    hi = g.hi.to_numpy().reshape(11, 101, 5) + z[:, :, 1]
    for pct, idx in [(95, 2), (99, 3)]:
        good = 100 * lo[:, :, idx] - pct * hi.max(2)
        bad = 100 * hi[:, :, :idx].max(2) - pct * lo.max(2)
        assert good.min() > 0 > bad.max()
        print(pct, "minimum feed", q[idx], "margins mV", good.min() / 1e8, bad.max() / 1e8)


if __name__ == "__main__":
    physics()
    calibration()
    five_feeds()
