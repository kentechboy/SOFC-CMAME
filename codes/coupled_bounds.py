"""Independent exponential FV and collocation tests of the coupled error bounds."""

import numpy as np
import pandas as pd
from scipy.integrate import solve_bvp
from threadpoolctl import threadpool_limits

from output_bounds import PARAMS, HERE, FLOWS
from depletion import finite_volume, physical
from cell_precracking_r16 import TREF, EA_CR, R, CURRENT_SCALE
from species import D, EPS
from volume4 import redistribute

# N2, H2, H2O relative to NH3. The first three overlap species.csv.
RATIOS = [
    (1, 1, 1),
    (1, 0.5, 2),
    (1, 2, 0.5),
    (0.5, 2, 1.5),
    (2, 0.5, 1.5),
    (0.25, 4, 2),
    (4, 0.25, 2),
]
GRIDS = [(64, 0), (128, 0), (256, 0), (512, 0), (512, 0.25)]
ALPHA = 0.69


def model(name, temp, flow, ratios, current=0.30, corner=None):
    p = PARAMS[name]["selected"]["parameters"]
    a, tf = flow / 100, temp + 273.15
    c = (current + np.exp(p[12])) / CURRENT_SCALE
    d = D * np.array([1, *ratios])
    dh, cw = d[2], c
    if corner is not None:
        da, dh, jw = corner
        d[0], dh, cw = D * da, D * dh, (jw + np.exp(p[12])) / CURRENT_SCALE

    def oxid(x, idx):
        z, r = (dh, c) if idx == 2 else (d[3], cw)
        return r * (x + z * (1 - np.exp((x - 1) / z)))

    def coeff(x, V):
        u, b, g = V
        h = 1.5 * a * (1 - g) - oxid(x, 2)
        t = a * (u + 0.5 * (1 - b)) + np.maximum(0.0, h) + oxid(x, 3)
        den = np.maximum(0.0, h) + EPS * t
        T = tf - p[11] * a * (1 - u)
        K = (
            np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / T))
            * a ** (-0.31)
            * den ** (-0.39)
            * t ** (-0.3)
        )
        shift = 0.39 * EPS / den + 0.3 / t
        return K, a * K * np.stack(
            (p[11] * EA_CR / (R * T * T) - shift, 0.5 * shift, 1.5 * (h > 0) * (0.39 / den + shift))
        )

    def rate(x, V):
        V = np.clip(V, 0.0, 1.0)
        return V[0] ** ALPHA * coeff(x, V)[0]

    return d[:3], coeff, rate, physical(p, flow, current, temperature=tf)


def fv(case, n, power, grid=None):
    """Eliminate the two product variables using their common face flux."""
    d, K, _, scalar = case
    x, u, _, _ = finite_volume(scalar, 128 if power else n)
    if power or grid is not None:
        new = redistribute(x, u, n, power) if grid is None else grid
        u, x = np.interp(new, x, u), new
    loc = np.r_[0.0, (x[:-1] + x[1:]) / 2, 1.0]
    z = u**ALPHA
    w = np.diff(loc)
    L = 1 / (-np.expm1(-np.diff(x)[:, None] / d[0]))
    eye = np.eye(n + 1)
    faces = np.vstack((L * eye[:-1] + (1 - L) * eye[1:], eye[-1]))
    maps = [eye]
    for di in d[1:]:
        M = eye.copy()
        r = np.exp(-np.diff(x) / di)
        for i in range(n - 1, -1, -1):
            M[i] = (1 - r[i]) * faces[i] + r[i] * M[i + 1]
        maps.append(M)
    balance = np.diff(faces, axis=0, prepend=np.zeros((1, n + 1)))
    for it in range(30):
        u = z ** (1 / ALPHA)
        k, dk = K(x, [M @ u for M in maps])
        J = np.r_[1.0, faces @ u]
        res = np.diff(J) + w * k * z
        if np.abs(res).sum() < 1.0e-10:
            flux = np.minimum.accumulate(np.maximum(0.0, J))
            return loc, flux, abs(J - flux).max(), it
        jac = balance + sum((w * z * b)[:, None] * M for b, M in zip(dk, maps))
        jac *= z ** (1 / ALPHA - 1) / ALPHA
        jac[np.diag_indices(n + 1)] += w * k
        z = np.clip(z - np.linalg.solve(jac, res), 0.0, 1.0)
    raise RuntimeError(("FV", n, max(abs(res))))


def reference(case):
    d, K, _, scalar = case
    x, u, _, _ = finite_volume(scalar, 256)
    y = np.tile(u, (4, 1))

    def rhs(x, y):
        s = y[0]
        power = eps**ALPHA * np.expm1(ALPHA * np.log1p(np.maximum(s, 0.0) / eps))
        power += ALPHA * eps ** (ALPHA - 1) * np.minimum(0.0, s)
        return np.vstack(((y[:3] - y[3]) / d[:, None], -K(x, y[:3])[0] * power))

    def jac(x, y):
        s = y[0]
        k, dk = K(x, y[:3])
        mat = np.zeros((4, 4, len(x)))
        for i in range(3):
            mat[i, i], mat[i, 3] = 1 / d[i], -1 / d[i]
        mat[3, :3] = rhs(x, y)[3] * dk / k
        mat[3, 0] -= k * ALPHA * (np.maximum(0.0, s) + eps) ** (ALPHA - 1)
        return mat

    def bc(l, r):
        return np.r_[l[3] - 1, r[:3] - r[3]]

    for eps, tol in [(1.0e-9, 1.0e-5), (1.0e-12, 1.0e-6), (1.0e-14, 1.0e-8)]:
        sol = solve_bvp(rhs, bc, x, y, tol=tol, bc_tol=1.0e-11, fun_jac=jac, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(sol.message)
        x, y = sol.x, sol.y
        if eps == 1.0e-12:
            coarse = sol.sol
    return sol.sol, coarse


def reconstruct(x, J, d, t):
    """Evaluate T_d J for a continuous piecewise linear flux at all t."""
    slope = np.diff(J) / np.diff(x)
    V = np.empty((3, len(J)))
    V[:, -1] = J[-1]
    for i in range(len(J) - 2, -1, -1):
        b = d * slope[i]
        V[:, i] = J[i] + b + (V[:, i + 1] - J[i + 1] - b) * np.exp((x[i] - x[i + 1]) / d)
    k = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    b = d[:, None] * slope[k]
    f = J[k] + slope[k] * (t - x[k])
    return f + b + (V[:, k + 1] - J[k + 1] - b) * np.exp((t - x[k + 1]) / d[:, None])


def sample(case, x, J, t, ref):
    d, _, rate, _ = case
    v = reconstruct(x, J, d, t)
    p = np.interp(t, x, J)
    f = rate(t, v)
    steps = np.diff(t) / 2
    G = p - 1 + np.r_[0.0, np.cumsum(steps * (f[1:] + f[:-1]))]
    S = np.ptp(G)
    lam = max(d) / d
    radius = abs(lam - lam[0])[:, None] * S
    omega = np.maximum(rate(t, v + radius) - f, f - rate(t, v - radius))
    upper = S + steps @ (omega[:-1] + omega[1:])
    err = abs(v - ref[:3]).max(axis=1)
    ef = abs(p - ref[3]).max()
    return np.r_[S, upper, err, ef, max(err / (lam * S)), ef / upper]


def profile_name(name, temp, flow, ratios, n, power):
    return f"{name}_{temp}_{int(flow)}_{RATIOS.index(ratios)}_{n}_{int(4 * power)}"


def run():
    rows, profiles = [], {}
    overlap = pd.read_csv(HERE / "species.csv")
    t = np.linspace(0, 1, 32769)
    for name in PARAMS:
        for temp in (700, 800):
            for flow in FLOWS:
                for rn, rh, rw in RATIOS:
                    case = model(name, temp, flow, (rn, rh, rw))
                    fine, coarse = reference(case)
                    ref = fine(t)
                    if rn == 1:
                        old = overlap.query(
                            "model==@name and temp==@temp and flow==@flow and index==60 and rh==@rh and rw==@rw"
                        )
                        assert len(old) == 1 and abs(old.outlet.iloc[0] - ref[0, -1]) < 1.0e-8
                    gap = np.max(abs(ref - coarse(t)), axis=1)
                    for n, power in GRIDS:
                        x, J, clip, it = fv(case, n, power)
                        key = profile_name(name, temp, flow, (rn, rh, rw), n, power)
                        profiles[key] = np.stack((x, J))
                        # Include all face nodes. Moved grids need local samples near the inlet.
                        if power:
                            local = np.linspace(x[:-1], x[1:], 65)
                            nodes = np.union1d(t, local)
                            sub = np.union1d(t[::2], local[::2])
                            low = sample(case, x, J, sub, fine(sub))
                            high = sample(case, x, J, nodes, fine(nodes))
                        else:
                            low = sample(case, x, J, t[::2], ref[:, ::2])
                            high = sample(case, x, J, t, ref)
                        S, B, u, b, h, p, ec, ef = high
                        rows.append(
                            dict(
                                model=name,
                                temp=temp,
                                flow=flow,
                                rn=rn,
                                rh=rh,
                                rw=rw,
                                n=n,
                                r=power,
                                steps=it,
                                clip=clip,
                                gap_fields=max(gap[:3]),
                                gap_flux=gap[3],
                                S=S,
                                B=B,
                                err_A=u,
                                err_N=b,
                                err_H=h,
                                err_J=p,
                                field_ratio=ec,
                                flux_ratio=ef,
                                change_S=abs(low[0] / S - 1),
                                change_B=abs(low[1] / B - 1),
                            )
                        )
                print(name, temp, flow, len(rows), flush=True)
    np.savez_compressed(HERE / "coupled_faces.npz", **profiles)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "coupled_bounds.csv", index=False)
    print(df.iloc[:, 7:].max())
    print(df.groupby(["rn", "rh"]).agg({"field_ratio": "max", "flux_ratio": "max"}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
