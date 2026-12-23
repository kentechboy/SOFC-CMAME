"""Steady ammonia decomposition and voltage with inlet precracking."""

from pathlib import Path
import os
import sys
from functools import lru_cache

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss


sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SOFC_USE_GPU", "false")
from analyze_experimental_data_v3_20261003_r3 import load_curve as load_curve

from profiles import NUMERICAL
from pressure_source_r16 import qr_pressure_step


OUT = NUMERICAL
R, F, TREF = 8.314462618, 96485.33212, 1073.15
FLOW_REF = 100.0 / (60 * 22414.0)  # mol/s, 0 Celsius and 1 atmosphere
CURRENT_SCALE = 2 * F * FLOW_REF  # A for the data's nominal 1 cm^2 area convention
GAUSS_ORDER = 8
SOLVER_DIAGNOSTICS = []
SOLVER_REFINEMENTS = []
FRONT_SOLVES = []
RELEASE = 1
H2_MOISTURE = 0.03
DISPERSION = 0.01  # nominal effective dimensionless axial dispersion
EA_CR = 120000.0  # J/mol; Ni--YSZ rate law used by Nemati et al. (2024)


@lru_cache(maxsize=None)
def operators(elements=8, dispersion=DISPERSION, quadrature_order=GAUSS_ORDER):
    n = elements + 4
    knots = np.r_[np.zeros(5), np.linspace(0, 1, elements + 1)[1:-1], np.ones(5)]
    x = np.array([np.mean(knots[i + 1 : i + 5]) for i in range(n)])
    basis = BSpline(knots, np.eye(n), 4)
    b, d1, d2 = basis(x), basis.derivative()(x), basis.derivative(2)(x)
    a = -dispersion * d2 + d1
    a[0] = b[0] - dispersion * d1[0]  # zero incoming extent flux
    a[-1] = d1[-1]  # zero outgoing diffusive flux
    gx, gw = leggauss(quadrature_order)
    gx = ((np.arange(elements)[:, None] + 0.5 * (gx + 1)) / elements).ravel()
    gw = np.tile(0.5 * gw / elements, elements)
    bg = basis(gx)
    return knots, x, b, a, gx, gw, bg


def oxidation_extent(x, current, dispersion):
    # Solution of -dispersion e'' + e' = current/CURRENT_SCALE,
    # e(0)-dispersion e'(0)=0, e'(1)=0. e(1)=current/CURRENT_SCALE.
    return (
        current[..., None]
        / CURRENT_SCALE
        * (x + dispersion - dispersion * np.exp((x - 1) / dispersion))
    )


@lru_cache(maxsize=None)
def oxidation_coefficients(elements=8, dispersion=DISPERSION):
    _, x, b, a, *_ = operators(elements, dispersion)
    closed = a.copy()
    closed[1:-1] += b[-1] - np.mean(a[1:-1], axis=0)
    forcing = np.ones(len(x))
    forcing[[0, -1]] = 0.0
    return np.linalg.solve(closed, forcing)


def rate_and_derivative(q, oxidation, temperature, feed, log_activity, cooling):
    ammonia = np.maximum(feed - q, 0.0)
    total = feed + q
    hterm = np.maximum(1.5 * q - oxidation, 0.0) + (750 / 101325.0) * total
    local_temperature = temperature - cooling * q
    activity = np.exp(log_activity + EA_CR / R * (1 / TREF - 1 / local_temperature))
    rate = activity * ammonia**0.69 * hterm ** (-0.39) * total ** (-0.30)
    derivative = rate * (
        -0.69 / np.maximum(ammonia, 1e-12)
        - 0.39 * (1.5 + 750 / 101325.0) / hterm
        - 0.30 / total
        - cooling * EA_CR / R / local_temperature**2
    )
    # At depletion only the Newton slope needs a one-sided difference. The rate stays zero.
    epsilon = max(feed * 1e-8, 1e-12)
    derivative = np.where(
        ammonia == 0.0,
        -activity * epsilon ** (-0.31) * hterm ** (-0.39) * total ** (-0.30),
        derivative,
    )
    return rate, derivative


def first_span_limit(
    feed, temperature, log_activity, cooling, elements, dispersion=DISPERSION, inlet=0.0
):
    """Lower bound on the exact first-span reaction integral for quartic splines."""
    h = 1.0 / elements
    d = (feed - inlet) / (1 + 4 * dispersion / h)
    eps = 750 / 101325.0
    k = np.exp(log_activity + EA_CR / R * (1 / TREF - 1 / (temperature - cooling * feed)))
    g = (1.5 + 2 * eps) * feed
    slope = 0.39 * (1.5 + eps) / g + 0.30 / (2 * feed)
    return h * k * d**0.69 * g ** (-0.39) * (2 * feed) ** (-0.30) * (1 / 3.76 + slope * d / 7.76)


def select_mesh(feed, temperature, log_activity, cooling, elements):
    while first_span_limit(feed, temperature, log_activity, cooling, elements) > feed:
        elements *= 2
    return elements


def cracking_profile(
    temperature,
    flow,
    current,
    log_activity,
    *,
    elements=8,
    dispersion=DISPERSION,
    complete=False,
    cooling=0.0,
    parasitic_current=0.02,
    quadrature_order=GAUSS_ORDER,
    inlet_extent=0.0,
):
    """Solve for ammonia consumption in units of the 100 sccm reference flow."""
    furnace_temperature = temperature
    if temperature <= 0 or cooling < 0 or parasitic_current < 0:
        raise ValueError("Nonphysical thermal or oxidation input")
    temperature = temperature + cooling * inlet_extent
    current = np.asarray(current, float)
    _, x, b, a, gx, gw, bg = operators(elements, dispersion, quadrature_order)
    feed = flow / 100.0
    if not 0 <= inlet_extent <= feed:
        raise ValueError("Inlet extent outside feed bounds")
    ec = (
        (current[:, None] + parasitic_current)
        / CURRENT_SCALE
        * oxidation_coefficients(elements, dispersion)
    )
    e, eg = ec @ b.T, ec @ bg.T
    if complete or inlet_extent == feed:
        if temperature - cooling * feed <= 0 or np.any(ec >= 1.5 * feed) or np.any(ec < 0):
            raise ValueError("Complete conversion violates temperature or hydrogen bounds")
        qg = np.full_like(eg, feed)
        return qg, eg, gx, gw, np.zeros(len(current))
    if (
        temperature - cooling * feed > 0
        and first_span_limit(
            feed, temperature, log_activity, cooling, elements, dispersion, inlet_extent
        )
        > feed - inlet_extent
    ):
        raise ValueError("Incompatible first span and global inventory. Refine the mesh.")
    # Evaluate at the inlet before applying the cooling correction.
    _ = np.exp(log_activity + EA_CR / R * (1 / TREF - 1 / temperature))
    initial = np.maximum(e / 1.5, inlet_extent)
    if np.any(initial >= feed):
        raise ValueError("Imposed current exhausts the available feed")
    local_activity = np.exp(
        log_activity + EA_CR / R * (1 / TREF - 1 / (temperature - cooling * initial))
    )
    q0 = qr_pressure_step(
        initial,
        feed,
        e,
        local_activity,
        x[None, :] + dispersion,
        temperature=temperature,
        cooling=cooling,
    )
    coeff = np.linalg.solve(b, q0.T).T
    # In a positive B-spline basis, coefficient bounds imply field bounds.
    lower = np.maximum(ec / 1.5, inlet_extent)
    if np.any(lower >= feed):
        raise ValueError("Imposed current exceeds available ammonia feed")
    interior_lower = lower + np.minimum(1e-12, 0.5 * (feed - lower))
    coeff = np.maximum(np.minimum(coeff, feed * (1 - 1e-10)), interior_lower)
    scale = np.maximum(np.linalg.norm(a, axis=1), 1.0)
    converged = np.zeros(len(current), bool)
    stalled = np.zeros(len(current), bool)
    for _ in range(70):
        q = coeff @ b.T
        rate, derivative = rate_and_derivative(q, e, temperature, feed, log_activity, cooling)
        gauss_rate, gauss_derivative = rate_and_derivative(
            coeff @ bg.T, eg, temperature, feed, log_activity, cooling
        )
        residual = coeff @ a.T - rate
        residual[:, 0] = coeff @ a[0] - inlet_extent
        residual[:, -1] = coeff @ a[-1]
        inventory = coeff @ b[-1] - inlet_extent - gauss_rate @ gw
        residual[:, 1:-1] += (inventory - np.mean(residual[:, 1:-1], axis=1))[:, None]
        norms = np.max(abs(residual) / scale, axis=1)
        converged |= norms < 2e-10
        if np.all(converged | stalled):
            break
        for k in np.flatnonzero(~(converged | stalled)):
            jac = a - derivative[k, :, None] * b
            jac[0], jac[-1] = a[0], a[-1]
            inventory_jac = b[-1] - (gw * gauss_derivative[k]) @ bg
            jac[1:-1] += inventory_jac - np.mean(jac[1:-1], axis=0)
            delta = np.linalg.solve(jac, -residual[k])
            trial = coeff[k] + delta
            if np.any(trial < lower[k]) or np.any(trial > feed):
                fit = lsq_linear(
                    jac / scale[:, None],
                    (jac @ coeff[k] - residual[k]) / scale,
                    bounds=(lower[k], np.full(len(x), feed)),
                    method="bvls",
                    tol=1e-11,
                )
                trial = fit.x
            # Damping reduces the physical residual, not the data error.
            step = 1.0
            while step > 1 / 256:
                candidate = coeff[k] + step * (trial - coeff[k])
                qc = b @ candidate
                rc, _ = rate_and_derivative(qc, e[k], temperature, feed, log_activity, cooling)
                rr = a @ candidate - rc
                rr[0], rr[-1] = a[0] @ candidate - inlet_extent, a[-1] @ candidate
                rg, _ = rate_and_derivative(
                    bg @ candidate, eg[k], temperature, feed, log_activity, cooling
                )
                inv = b[-1] @ candidate - inlet_extent - gw @ rg
                rr[1:-1] += inv - np.mean(rr[1:-1])
                if np.max(abs(rr) / scale) <= (1.0 - 1e-4 * step) * norms[k]:
                    break
                step *= 0.5
            if step <= 1 / 256:
                stalled[k] = True
            else:
                coeff[k] = candidate
    qg = coeff @ bg.T
    raw_rate, _ = rate_and_derivative(coeff @ b.T, e, temperature, feed, log_activity, cooling)
    gauss_rate, _ = rate_and_derivative(qg, eg, temperature, feed, log_activity, cooling)
    residual = coeff @ a.T - raw_rate
    residual[:, 0] = coeff @ a[0] - inlet_extent
    residual[:, -1] = coeff @ a[-1]
    inventory = coeff @ b[-1] - inlet_extent - gauss_rate @ gw
    residual[:, 1:-1] += (inventory - np.mean(residual[:, 1:-1], axis=1))[:, None]
    defect = np.max(abs(residual) / scale, axis=1)
    needs_constraints = (defect > 2e-6) | (abs(inventory) > 1e-9 * max(1.0, feed))
    if np.any(needs_constraints):
        if False:  # fixed-mesh verification
            return cracking_profile(
                furnace_temperature,
                flow,
                current,
                log_activity,
                elements=2 * elements,
                dispersion=dispersion,
                cooling=cooling,
                parasitic_current=parasitic_current,
                quadrature_order=quadrature_order,
                inlet_extent=inlet_extent,
            )
        # At depletion the conservation constraints can preclude a zero residual.
        for k in np.flatnonzero(needs_constraints):

            def objective(c):
                r, rp = rate_and_derivative(b @ c, e[k], temperature, feed, log_activity, cooling)
                rr = (a @ c - r)[1:-1] / scale[1:-1]
                jj = (a - rp[:, None] * b)[1:-1] / scale[1:-1, None]
                return 0.5 * rr @ rr, jj.T @ rr

            def equality(c):
                rg, _ = rate_and_derivative(bg @ c, eg[k], temperature, feed, log_activity, cooling)
                return np.array(
                    [a[0] @ c - inlet_extent, a[-1] @ c, b[-1] @ c - inlet_extent - gw @ rg]
                )

            def equality_jac(c):
                _, rp = rate_and_derivative(bg @ c, eg[k], temperature, feed, log_activity, cooling)
                return np.vstack((a[0], a[-1], b[-1] - (gw * rp) @ bg))

            # Leave the first saturated coefficient free so the front can move.
            sat = coeff[k] == feed
            hits = np.flatnonzero(sat[:-1] & sat[1:])
            if RELEASE is not None and hits.size and hits[0] >= 2:
                n = min(int(hits[0]) + RELEASE, len(x) - 2)

                def extend(z):
                    return np.r_[z, np.full(len(x) - n, feed)]

                def reduced(z):
                    value, g = objective(extend(z))
                    return value, g[:n]

                fit = minimize(
                    reduced,
                    coeff[k, :n],
                    jac=True,
                    method="SLSQP",
                    bounds=list(zip(lower[k, :n], np.full(n, feed))),
                    constraints={
                        "type": "eq",
                        "fun": lambda z: equality(extend(z))[[0, 2]],
                        "jac": lambda z: equality_jac(extend(z))[[0, 2], :n],
                    },
                    options={"ftol": 1e-13, "maxiter": 600},
                )
                candidate = extend(fit.x)
                if (
                    fit.success
                    and np.min(np.diff(candidate)) >= -1e-12
                    and np.max(abs(equality(candidate))) <= 1e-9 * max(1.0, feed)
                ):
                    FRONT_SOLVES.append((n, fit.nit))
                    coeff[k] = candidate
                    continue
            fit = minimize(
                objective,
                coeff[k],
                jac=True,
                method="SLSQP",
                bounds=list(zip(lower[k], np.full(len(x), feed))),
                constraints={"type": "eq", "fun": equality, "jac": equality_jac},
                options={"ftol": 1e-13, "maxiter": 600},
            )
            if not fit.success:
                start = np.maximum(interior_lower[k], feed * (0.05 + 0.85 * x))
                fit = minimize(
                    objective,
                    start,
                    jac=True,
                    method="SLSQP",
                    bounds=list(zip(lower[k], np.full(len(x), feed))),
                    constraints={"type": "eq", "fun": equality, "jac": equality_jac},
                    options={"ftol": 1e-13, "maxiter": 1000},
                )
            if not fit.success and np.max(abs(coeff[k, -2:] - feed)) < 1e-5 * feed:
                # At complete outlet depletion, the last two coefficients
                # are on the upper face. The Neumann equality is automatic
                # there and must not be retained as a redundant constraint.
                def expand(z):
                    return np.r_[z, feed, feed]

                def free_objective(z):
                    value, gradient = objective(expand(z))
                    return value, gradient[:-2]

                fit_free = minimize(
                    free_objective,
                    coeff[k, :-2],
                    jac=True,
                    method="SLSQP",
                    bounds=list(zip(lower[k, :-2], np.full(len(x) - 2, feed))),
                    constraints={
                        "type": "eq",
                        "fun": lambda z: equality(expand(z))[[0, 2]],
                        "jac": lambda z: equality_jac(expand(z))[[0, 2], :-2],
                    },
                    options={"ftol": 1e-13, "maxiter": 1000},
                )
                if fit_free.success:
                    fit.x = expand(fit_free.x)
                    fit.success = True
            if (
                (not fit.success or np.max(abs(equality(fit.x))) > 1e-9 * max(1.0, feed))
                and elements >= 64
                and quadrature_order < 32
            ):
                return cracking_profile(
                    furnace_temperature,
                    flow,
                    current,
                    log_activity,
                    elements=elements,
                    dispersion=dispersion,
                    complete=complete,
                    cooling=cooling,
                    parasitic_current=parasitic_current,
                    quadrature_order=2 * quadrature_order,
                    inlet_extent=inlet_extent,
                )
            if not fit.success or np.max(abs(equality(fit.x))) > 1e-9 * max(1.0, feed):
                raise RuntimeError(
                    "Bounded steady solve did not meet its integral constraints: "
                    + str(fit.message)
                )
            coeff[k] = fit.x
        qg = coeff @ bg.T
    final_rate, _ = rate_and_derivative(coeff @ b.T, e, temperature, feed, log_activity, cooling)
    final_gauss_rate, _ = rate_and_derivative(
        coeff @ bg.T, eg, temperature, feed, log_activity, cooling
    )
    residual = coeff @ a.T - final_rate
    residual[:, 0] = coeff @ a[0] - inlet_extent
    residual[:, -1] = coeff @ a[-1]
    inventory = coeff @ b[-1] - inlet_extent - final_gauss_rate @ gw
    residual[:, 1:-1] += (inventory - np.mean(residual[:, 1:-1], axis=1))[:, None]
    defect = np.max(abs(residual) / scale, axis=1)
    check_x, check_w = leggauss(2 * quadrature_order)
    check_x = ((np.arange(elements)[:, None] + 0.5 * (check_x + 1)) / elements).ravel()
    check_w = np.tile(0.5 * check_w / elements, elements)
    spline = BSpline(operators(elements, dispersion)[0], np.eye(len(x)), 4)
    check_b = spline(check_x)
    check_q, check_e = coeff @ check_b.T, ec @ check_b.T
    check_rate, _ = rate_and_derivative(check_q, check_e, temperature, feed, log_activity, cooling)
    independent_inventory = coeff @ b[-1] - inlet_extent - check_rate @ check_w
    if np.max(abs(independent_inventory)) > 1e-8 * max(1.0, feed):
        if quadrature_order >= 64:
            raise RuntimeError("Independent reaction integration has not converged")
        return cracking_profile(
            furnace_temperature,
            flow,
            current,
            log_activity,
            elements=elements,
            dispersion=dispersion,
            complete=complete,
            cooling=cooling,
            parasitic_current=parasitic_current,
            quadrature_order=2 * quadrature_order,
            inlet_extent=inlet_extent,
        )
    boundary = np.maximum(abs(coeff @ a[0] - inlet_extent), abs(coeff @ a[-1]))
    SOLVER_DIAGNOSTICS.append(
        dict(
            elements=elements,
            quadrature_order=quadrature_order,
            independent_inventory_max=float(np.max(abs(independent_inventory))),
            boundary_max=float(np.max(boundary)),
            minimum_ammonia=float(np.min(feed - check_q)),
            minimum_hydrogen=float(np.min(1.5 * check_q - check_e)),
        )
    )
    return qg, eg, gx, gw, defect


def voltage(
    parameters,
    temperature,
    fuel,
    flow,
    current,
    *,
    elements=8,
    dispersion=DISPERSION,
    complete=False,
    return_fields=False,
    pre_contact=0.0,
    sensible=False,
):
    """Use the first seven parameters for hydrogen and the next six for ammonia."""
    p = parameters
    current = np.asarray(current, float)
    _, _, _, _, gx, gw, _ = operators(elements, dispersion)
    if fuel == "H2":
        *_, bg = operators(elements, dispersion)
        ec = current[:, None] / CURRENT_SCALE * oxidation_coefficients(elements, dispersion)
        e = ec @ bg.T
        h2 = flow / 100.0 - e
        water = 2.0 * H2_MOISTURE / (1 - H2_MOISTURE) + e
        total = 2.0 / (1 - H2_MOISTURE)
        ph, pw = h2 / total, water / total
        residual_fraction = np.zeros_like(ph)
        defect = np.zeros(len(current))
    else:
        # Effective heat balance G(Tf-T) = F*Cp*(T-Tin) + Hcr*F*chi.
        if len(p) > 13:
            beta = np.exp(p[13])
            inlet_temperature = p[14]
            heat_capacity_flow = beta * flow / 100.0
            temperature = (temperature + heat_capacity_flow * inlet_temperature) / (
                1 + heat_capacity_flow
            )
            cooling = p[11] / (1 + heat_capacity_flow)
        else:
            cooling = p[11]
        if pre_contact < 0:
            raise ValueError("Upstream contact parameter must be nonnegative")
        feed = flow / 100.0
        activity = np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / temperature))
        inlet_extent = (
            feed
            if np.isinf(pre_contact)
            else float(
                qr_pressure_step(0.0, feed, 0.0, activity, pre_contact, temperature=temperature)
            )
        )
        if sensible:
            cooling = cooling / (1 + 0.00106 * p[11] * feed)
        q, e, gx, gw, defect = cracking_profile(
            temperature,
            flow,
            current,
            p[7],
            elements=elements,
            dispersion=dispersion,
            complete=complete,
            cooling=cooling,
            parasitic_current=np.exp(p[12]),
            inlet_extent=inlet_extent,
        )
        total = flow / 100.0 + q
        ph, pw = (1.5 * q - e) / total, e / total
        residual_fraction = (flow / 100.0 - q) / total
        temperature = temperature - cooling * (q @ gw - inlet_extent)
    if np.min(ph) <= 0:
        raise ValueError("Fuel-state hydrogen is not positive")
    mean_ph = ph @ gw
    equilibrium = (
        1.253
        - 0.00024516 * temperature
        + R * temperature / (2 * F) * (np.log(ph * np.sqrt(0.21) / pw) @ gw)
    )
    delta = 1 / temperature - 1 / TREF
    j0 = np.exp(p[0] - p[1] * 1e5 / R * delta)
    resistance = np.exp(p[2] + p[3] * 1e5 / R * delta)
    if fuel == "NH3" and len(p) > 15:
        resistance += np.exp(p[15] + p[16] * 1e5 / R * delta) * (residual_fraction @ gw)
    if fuel == "NH3":
        j0 *= np.exp(p[8])
        offset = p[9] + p[10] * (temperature - TREF) / 100.0
    else:
        offset = 0.0
    limiting = np.exp(p[6]) * (temperature / TREF) ** 0.75 * mean_ph
    if np.any(current >= limiting):
        raise ValueError("Current exceeds the porous-electrode limiting current")
    diffusion_loss = -R * temperature / (2 * F) * np.log1p(-current / limiting)
    v = (
        equilibrium
        - p[4]
        - p[5] * (temperature - TREF) / 100.0
        - offset
        - R * temperature / F * np.arcsinh(current / (2 * j0))
        - current * resistance
        - diffusion_loss
    )
    if return_fields:
        return v, {
            "x": gx,
            "h2": ph,
            "water": pw,
            "residual_ammonia": residual_fraction,
            "defect": defect,
            "temperature_K": np.broadcast_to(temperature, current.shape),
            "area_resistance_ohm_cm2": np.broadcast_to(resistance, current.shape),
        }
    return v


LOWER = np.array(
    [-6.0, 0.05, -5.0, 0.05, -0.15, -0.08, -3.0, -4.0, -6.0, -0.3, -0.15, 0.0, np.log(1e-5)]
)
UPPER = np.array([2.0, 2.0, 2.0, 2.0, 0.4, 0.08, 6.0, 4.0, 6.0, 0.5, 0.15, 200.0, np.log(0.5)])
INITIAL = np.array(
    [
        np.log(0.15),
        0.8,
        np.log(0.4),
        0.6,
        0.06,
        -0.025,
        np.log(20.0),
        np.log(1.0),
        np.log(2.0),
        0.20,
        -0.03,
        40.0,
        np.log(0.02),
    ]
)
