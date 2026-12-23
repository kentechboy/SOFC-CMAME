"""Cell 5. Use two pre-ramp spectra and crossing voltages below the test range."""

from itertools import product

import numpy as np
import pandas as pd

from crossings import crossings
from plateau_test import HERE, COEF, a, j, t, y, obs, predict, fit, gains, rms, ramp
from history_bounds import D, E0, E1

data = HERE.parent / "experimental"
x = j[:, 0]
logs = pd.read_csv(data / "history.csv")
band = pd.read_csv(data / "lowfreq.csv")
slopes = ["lf75", "lf55"]


def history(temp):
    runs = logs[logs.temp == temp].sort_values("start")
    assert runs.flow.tolist() == [100, 10, 20, 50, 100, 200]
    spectra = band[band.temp == temp]

    def z(series, q):
        f = spectra[(spectra.series == series) & (spectra.flow == q)]
        assert len(f) == 6 and np.allclose(f.freq, spectra.freq.iloc[:6])
        line = runs[runs.flow == q].iloc[0 if series == "early" else -1]
        assert np.allclose(f[slopes].iloc[-1], line[slopes].astype(float))
        return 1000 * f[slopes].to_numpy()

    high = z("main", 200) - z("main", 100)
    state = z("main", 100) - z("early", 100)
    repeats = runs[runs.flow == 100]
    print("0.75 V bias current magnitudes (mA), main high feeds", -runs.i75_mA.to_numpy()[-3:])
    print(
        temp,
        "rest change early-main, high minus main (mV)",
        1000 * (repeats.rest_V.iloc[0] - repeats.rest_V.iloc[1]),
        1000 * runs.rest_V.diff().iloc[-1],
    )
    print(
        "high-flow change (mOhm cm2)",
        high.mean(0),
        high.mean(),
        "omit each frequency",
        (high.sum() - high.sum(1)) / 10,
    )
    print("state slopes", state.mean(0), state.mean(), "last 0.55 V point", state[-1, 1])
    # No interpolation segment in the low-current part touches the test segment.
    prefix = np.arange(40, 60) / 400
    v = []
    test = pd.read_csv(HERE / "transfer_sweeps.csv").query("cell==5 and temp==@temp")
    for file in repeats.file:
        r = pd.read_csv(data / file).to_numpy()
        hits = crossings(r[:, 2], r[:, 0], np.r_[prefix, x])
        assert np.ceil(max(o["positions"][0] for o in hits[:20])) < np.floor(
            min(o["positions"][0] for o in hits[20:])
        )
        line = np.array([o["first_V"] for o in hits])
        assert np.allclose(
            line[20:], test[test.file == file].sort_values("index")["first"], atol=1e-12, rtol=0
        )
        v.append(1000 * line)
    diff = np.subtract(*v)
    if temp == 800:
        assert (diff[20:] - 40 * x > 0.56).all()
        assert round(1000 * high.mean()) == D
        assert np.all((high.sum() - high.sum(1)) / 10 > 2) and np.all(
            (high.sum() - high.sum(1)) / 10 < 9
        )
        assert np.allclose(diff[20:], 1000 * obs[obs.alt].sort_values("index")["first"] - y[:, 3])
    print("single endpoint error", rms(diff[20:] - x * state[-1, 1]))
    return (prefix, diff[:20], diff[20:], state.mean()), (state.sum() - state.sum(1)) / 10


def transfer(pairs, temp, train=slice(None), use_band=True, n=20):
    # Only the other temperature supplies a target-range voltage difference.
    def components(key):
        u, v, _, r = pairs[key]
        b = np.polyfit(u[:n], v[:n], 1)[0]
        return v[:n].mean(), u[:n].mean(), b, (r if use_band else 0) - b

    other = 1500 - temp
    mean, center, b, step = components(other)
    reg = step * (x[train] - center)
    residual = pairs[other][2][train] - mean - b * (x[train] - center)
    weight = np.clip(reg @ residual / (reg @ reg), 0.0, 1.0)
    mean, center, b, step = components(temp)
    slope = b + weight * step
    c = np.rint(1000 * np.array([mean - slope * center, slope])).astype(int)
    return weight, c, (c[0] + c[1] * x) / 1000


def evaluate():
    out = {"j": x}
    pairs, omitted = {}, {}
    for temp in (700, 800):
        pairs[temp], omitted[temp] = history(temp)
    # Omit the same frequency at both biases and temperatures, re-estimating the weight.
    for i in range(6):
        reduced = {temp: (*values[:3], omitted[temp][i]) for temp, values in pairs.items()}
        w, _, change = transfer(reduced, 800)
        error = rms(pairs[800][2] - change)
        assert 0.53 < error < 0.59
        print("Omit frequency index", i, "weight, error", w, error)
    for temp in (700, 800):
        u, v, delta, r = pairs[temp]
        start = np.polyval(np.polyfit(u, v, 1), x)
        weight, c, h = transfer(pairs, temp)
        zero = transfer(pairs, temp, use_band=False)[2]
        shorter = transfer(pairs, temp, n=17)[2]
        print(
            temp,
            "weight from other temperature",
            weight,
            "coefficients",
            c,
            "slope of observations",
            np.polyfit(x, delta, 1),
        )
        print("at 0.15,0.30,0.40", delta[[0, 60, 100]], h[[0, 60, 100]])
        for label, vec in [("observed", delta), ("prefix", start), ("eis", x * r), ("combined", h)]:
            out[f"{label}{temp}"] = vec
        print(
            "contrast RMSE: none, prefix, PEIS, combined, zero instead of PEIS, 17 points",
            [float(rms(delta - w)) for w in (0, start, x * r, h, zero, shorter)],
        )
    assert tuple(c) == (E0, E1)
    z = y.copy()
    z[:, 3] += delta

    def model(idx, train, d=D):
        # Equivalent to refitting the common slope at the two balanced feed anchors.
        v = predict(fit((20, 200), train)) - t * (a - 1.1) * d / 1000
        return v[idx]

    v = model(slice(None), slice(None))
    block = v.copy()
    bh = h.copy()
    for b in np.array_split(np.arange(len(x)), 5):
        train = np.setdiff1d(np.arange(len(x)), b)
        block[b] = model(b, train)
        bh[b] = transfer(pairs, 800, train)[2][b]
    print("omitting corresponding blocks at both temperatures, contrast RMSE", rms(delta - bh))
    out["blocked_change"] = bh
    g = gains(y)[:, 1]
    for name, w in [("observed", y), ("P", predict(COEF)), ("H", v), ("blocked", block)]:
        gain = gains(w)
        out[name + "_G1"], out[name + "_G2"] = gain.T
        pred = gain[:, 1]
        print(name, "main gain and voltage RMSE", rms(gain - gains(y)), rms(w - y))
        print(
            "G2",
            pred[[0, 60, 100]],
            "last 21 mean",
            pred[-21:].mean(),
            "negatives, true, false",
            sum(pred < 0),
            sum((pred < 0) & (g < 0)),
            sum((pred < 0) & (g >= 0)),
        )
        if name == "observed":
            continue
        for label, change in [
            ("none", 0),
            ("prefix", start),
            ("combined", bh if name == "blocked" else h),
        ]:
            alt = w.copy()
            alt[:, 3] += change
            print(
                "earlier", label, "G1,G2,V100", rms(gains(alt) - gains(z)), rms(alt[:, 3] - z[:, 3])
            )
            if name == "H":
                print("mixed margin at 50, 0.40 A/cm2", alt[-1, 2] - 0.95 * alt[-1].max())
            if name == "H" and label == "combined":
                out["mixed_G1"], out["mixed_G2"] = gains(alt).T
    for d in [2000, 9000]:
        w = model(slice(None), slice(None), d)
        print("D", d / 1000, "G2 at 0.4, gain errors", gains(w)[-1, 1], rms(gains(w) - gains(y)))
    prior = pd.read_csv(HERE / "plateau_gains.csv")[
        ["blocked_50_100", "blocked_100_200"]
    ].to_numpy()
    assert (rms(gains(block) - gains(y)) < rms(prior - gains(y))).all()
    ix = np.flatnonzero(ramp("low")[:, 4] != ramp("high")[:, 4])
    assert np.array_equal(ix, [10, 21, 43, 62])
    for tags in product((0, 1), repeat=len(ix)):
        u = y.copy()
        u[ix, 4] = np.where(tags, ramp("high")[ix, 4], ramp("low")[ix, 4])
        ref = predict(fit((20, 200), Y=u))
        hist = ref - t * (a - 1.1) * D / 1000
        assert (rms(gains(hist) - gains(u)) < rms(gains(ref) - gains(u))).all()
        assert -0.722 < gains(hist)[-1, 1] < -0.625
    print(
        "Linear slopes of second gain",
        [np.polyfit(x, gains(w)[:, 1], 1)[0] for w in (y, predict(COEF), v)],
    )

    pd.DataFrame(out).to_csv(HERE / "history_gains.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    evaluate()
