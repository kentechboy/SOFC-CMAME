"""Regularized boundary-value reference for the steady ammonia calculations."""

import numpy as np
from scipy.integrate import solve_bvp

import cell_precracking_r16 as baseline


def reference(temperature, feed, current, parameters, initial, records):
    """Extend the rate below zero for Newton steps only, then check the final field."""
    delta = baseline.DISPERSION
    current_total = current + np.exp(parameters[12])
    target = np.linspace(0, 1, 4001)
    grid = np.linspace(0, 1, 401)
    guess = np.vstack((feed - initial(grid), -initial.derivative()(grid)))
    prior = None
    prior_flux = None
    final = None
    for relative_epsilon, tolerance in (
        (1e-6, 1e-7),
        (1e-8, 1e-7),
        (1e-10, 1e-7),
        (1e-12, 1e-7),
        (1e-14, 1e-7),
        (1e-14, 1e-9),
    ):
        epsilon = feed * relative_epsilon

        def source(x, remaining):
            q = feed - remaining
            positive = np.maximum(remaining, 0.0)
            power = epsilon**0.69 * np.expm1(0.69 * np.log1p(positive / epsilon))
            derivative = 0.69 * (positive + epsilon) ** (-0.31)
            power = np.where(remaining >= 0, power, derivative * remaining)
            oxidation = baseline.oxidation_extent(x, np.asarray(current_total), delta)
            total = feed + q
            hydrogen = 1.5 * q - oxidation
            hterm = np.maximum(hydrogen, 0.0) + (750 / 101325.0) * total
            local_temperature = temperature - parameters[11] * q
            activity = np.exp(
                parameters[7]
                + baseline.EA_CR / baseline.R * (1 / baseline.TREF - 1 / local_temperature)
            )
            factor = activity * hterm ** (-0.39) * total ** (-0.30)
            log_derivative = (
                0.39 * (1.5 * (hydrogen > 0) + 750 / 101325.0) / hterm
                + 0.30 / total
                + parameters[11] * baseline.EA_CR / baseline.R / local_temperature**2
            )
            return factor * power, factor * (derivative + power * log_derivative)

        def rhs(x, y):
            rate, _ = source(x, y[0])
            return np.vstack((y[1], (y[1] + rate) / delta))

        def jacobian(x, y):
            _, derivative = source(x, y[0])
            jac = np.zeros((2, 2, len(x)))
            jac[0, 1] = 1.0
            jac[1, 0] = derivative / delta
            jac[1, 1] = 1 / delta
            return jac

        def boundary(left, right):
            return np.array([left[0] - delta * left[1] - feed, right[1]])

        result = solve_bvp(
            rhs,
            boundary,
            grid,
            guess,
            fun_jac=jacobian,
            tol=tolerance,
            bc_tol=1e-11,
            max_nodes=50000,
        )
        values, derivative = result.sol(target)
        flux = values - delta * derivative
        flux_change = np.nan if prior_flux is None else float(np.max(abs(flux - prior_flux)) / feed)
        prior_flux = flux
        hydrogen = 1.5 * (feed - values) - baseline.oxidation_extent(
            target, np.asarray(current_total), delta
        )
        change = np.nan if prior is None else float(np.max(abs(values - prior)))
        records.append(
            dict(
                relative_epsilon=relative_epsilon,
                bvp_tolerance=tolerance,
                success=bool(result.success),
                nodes=len(result.x),
                maximum_change=change,
                maximum_flux_change=flux_change,
                minimum_remaining=float(values.min()),
                maximum_remaining=float(values.max()),
                minimum_hydrogen=float(hydrogen.min()),
                maximum_rms_residual=float(result.rms_residuals.max()),
                boundary_defect=float(max(abs(boundary(result.y[:, 0], result.y[:, -1])))),
                message=result.message,
            )
        )
        if not result.success:
            raise RuntimeError("Independent regularized BVP failed: " + result.message)
        if values.min() < -1e-9 * feed or values.max() > feed * (1 + 1e-9):
            raise RuntimeError("Reference ammonia is inadmissible")
        if hydrogen.min() < -1e-9 * feed:
            raise RuntimeError("Reference hydrogen is inadmissible")
        prior = values
        grid, guess = result.x, result.y
        final = result
    epsilon_gap = records[-2]["maximum_change"]
    tolerance_gap = records[-1]["maximum_change"]
    if max(epsilon_gap, tolerance_gap) > 1e-7 * max(1.0, feed):
        raise RuntimeError("Independent reference refinement did not converge")
    return final, epsilon_gap, tolerance_gap
