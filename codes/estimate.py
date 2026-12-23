"""Fit the two voltage laws to the training sweeps."""

from pathlib import Path
import csv

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

import cell_interface_r17 as counter

base = counter.reactor
D = Path(__file__).resolve().parents[1] / "data" / "experimental" / "calibration"
with (D / "training.csv").open(newline="") as stream:
    inputs = list(csv.DictReader(stream))
    for r in inputs:
        r["temperature_C"] = int(r["temperature_C"])
        r["flow_sccm"] = int(r["flow_sccm"])


def load(r):
    path = D / r["file"]
    curve = base.load_curve(path)
    assert len(curve) == len(path.read_text(encoding="utf8").strip().splitlines()) - 1
    return curve


def samples(r):
    curve = load(r)
    eligible = curve[(curve.current_density_A_cm2 > 0) & (curve.voltage_V >= 0.2)]
    sample = eligible.iloc[np.linspace(0, len(eligible) - 1, 13).round().astype(int)]
    assert len(sample.index.unique()) == 13
    return dict(
        file=r["file"],
        T=r["temperature_C"] + 273.15,
        Q=r["flow_sccm"],
        fuel=r["fuel"],
        data_rows=(sample.index + 1).tolist(),
        j=sample.current_density_A_cm2.to_numpy(),
        v=sample.voltage_V.to_numpy(),
    )


def fit(module, p, ix, data, starts, complete):
    def errors(x):
        params = p.copy()
        params[ix] = x
        return np.concatenate(
            [
                module.voltage(
                    params, r["T"], r["fuel"], r["Q"], r["j"], elements=32, complete=complete
                )
                - r["v"]
                for r in data
            ]
        )

    def loss(x):
        try:
            return errors(x)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # A failed trial still needs one residual for each sampled voltage.
            return np.full(13 * len(data), 5.0)

    trials = []
    for x in starts:
        result = least_squares(
            loss,
            x,
            bounds=(base.LOWER[ix], base.UPPER[ix]),
            max_nfev=500,
            x_scale="jac",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        try:
            rmse = float(1000 * np.sqrt(np.mean(errors(result.x) ** 2)))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            rmse = None
        trials.append(
            dict(
                start=x.tolist(),
                x=result.x.tolist(),
                success=bool(result.success),
                message=result.message,
                rmse_mV=rmse,
                nfev=result.nfev,
            )
        )
    converged = [t for t in trials if t["success"] and t["rmse_mV"] is not None]
    if not converged:
        raise RuntimeError(str(trials))
    best = min(converged, key=lambda t: t["rmse_mV"])
    p[ix] = best["x"]
    return dict(parameters=p.tolist(), rmse_mV=best["rmse_mV"], trials=trials)


def run():
    hydrogen = [samples(r) for r in inputs if r["role"] == "hydrogen"]
    ammonia = [samples(r) for r in inputs if r["role"] == "ammonia"]
    assert len(hydrogen) == 24 and len(ammonia) == 5
    assert {round(r["T"] - 273.15, 6) for r in hydrogen} == {550, 600, 650, 750, 800, 850}
    assert all(r["T"] != 1073.15 for r in ammonia)
    training = [
        {k: v for k, v in sweep.items() if k not in ("j", "v")} for sweep in hydrogen + ammonia
    ]
    results = {"training": training}
    for name, module in [("original", base), ("countertransport", counter)]:
        p = base.INITIAL.copy()
        h2_fit = fit(
            module,
            p,
            np.arange(7),
            hydrogen,
            [p[:7].copy(), np.array([-2.0, 1.0, -1.0, 0.8, 0.03, 0.0, np.log(50.0)])],
            True,
        )
        p[7] = 0.0
        nh3_fit = fit(
            module,
            p,
            np.arange(8, 13),
            ammonia,
            [p[8:].copy(), np.array([1.0, 0.1, 0.0, 10.0, np.log(0.01)])],
            True,
        )
        results[name] = dict(hydrogen=h2_fit, ammonia=nh3_fit)
        print(name, h2_fit["rmse_mV"], nh3_fit["rmse_mV"], p, flush=True)
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
