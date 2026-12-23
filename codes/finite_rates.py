"""Scan ammonia activity with cooling and background oxidation held constant."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from estimate import base, counter, inputs, samples, run as estimate


def _fit_at_activity(module, p, data):
    # At a given activity the two fits share the same transport solution.
    pieces = []
    for sweep in data:
        voltage, fields = module.voltage(
            p,
            sweep["T"],
            "NH3",
            sweep["Q"],
            sweep["j"],
            elements=32,
            complete=False,
            return_fields=True,
        )
        temp = fields["temperature_K"]
        j0 = np.exp(p[0] - p[1] * 1e5 / base.R * (1 / temp - 1 / base.TREF))
        pieces.append((temp, sweep["j"] / (2 * j0), voltage - sweep["v"]))
    temp, current, error = [np.concatenate(column) for column in zip(*pieces)]

    def residual(x):
        activation = np.arcsinh(current * np.exp(-p[8])) - np.arcsinh(current * np.exp(-x[0]))
        return (
            error
            + base.R * temp / base.F * activation
            + (p[9] - x[1])
            + (p[10] - x[2]) * (temp - base.TREF) / 100.0
        )

    fits = [
        least_squares(
            residual,
            start,
            bounds=(base.LOWER[8:11], base.UPPER[8:11]),
            x_scale="jac",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        for start in (p[8:11], base.INITIAL[8:11])
    ]
    best = min((fit for fit in fits if fit.success), key=lambda fit: fit.cost)
    candidate = p.copy()
    candidate[8:11] = best.x
    return float(1000 * np.sqrt(np.mean(best.fun**2))), candidate.tolist()


def _write_results(results):
    out = Path(__file__).resolve().parents[1] / "output"
    out.mkdir(exist_ok=True)
    with (out / "refitted_profiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "index", "value"])
        for name, result in results.items():
            writer.writerows((name, i, v) for i, v in enumerate(result["selected"]["parameters"]))
    with (out / "activity_scan.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "log_activity", "success", "rmse_mV", "reason"])
        for name, result in results.items():
            for row in result["profile"]:
                writer.writerow(
                    [
                        name,
                        row["log_activity"],
                        row["success"],
                        row.get("rmse_mV"),
                        row.get("reason"),
                    ]
                )


def run():
    estimates = estimate()
    data = [samples(row) for row in inputs if row["role"] == "ammonia"]
    results = {}
    for name, module in (("original", base), ("countertransport", counter)):
        p = np.array(estimates[name]["ammonia"]["parameters"])
        profiles = []
        for logk in np.arange(-4.0, 4.01, 0.5):
            p[7] = logk
            row = {"log_activity": logk}
            try:
                rmse, params = _fit_at_activity(module, p, data)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row.update(success=False, reason=str(exc))
            else:
                row.update(success=True, rmse_mV=rmse, parameters=params)
            profiles.append(row)
            print(name, logk, row.get("rmse_mV", row.get("reason")), flush=True)

        best = min((row for row in profiles if row["success"]), key=lambda row: row["rmse_mV"])
        params = np.array(best["parameters"])
        errors = []
        for sweep in data:
            voltage = module.voltage(
                params, sweep["T"], "NH3", sweep["Q"], sweep["j"], elements=32, complete=False
            )
            errors.append(voltage - sweep["v"])
        rmse = 1000 * np.sqrt(np.mean(np.concatenate(errors) ** 2))
        np.testing.assert_allclose(rmse, best["rmse_mV"], atol=1e-8)
        results[name] = {"selected": best, "profile": profiles}

    _write_results(results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
