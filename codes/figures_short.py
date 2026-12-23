"""Regenerate the six article figures from the archived calculations."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from depletion import designed, solve, source

from profiles import NUMERICAL

here = NUMERICAL
blue, rust, ink, teal = "#0068a6", "#be4d12", "#1e3040", "#007f73"
light = "#d6eaf6"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.25,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.5,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.6,
        "lines.markeredgewidth": 0.85,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "hatch.linewidth": 0.45,
    }
)


def panels(a, b, h=2.45):
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.56, h))
    fig.subplots_adjust(left=0.101, right=0.975, bottom=0.285, top=0.84, wspace=0.375)
    for ax, tag, title in [(left, "a", a), (right, "b", b)]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.45, color="#dbe2e6")
        ax.annotate(
            f"({tag})  {title}",
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -34),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            weight="normal",
        )
    return fig, left, right


def save(fig, name, handles=None):
    if handles:
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            frameon=False,
            bbox_to_anchor=(0.52, 1.016),
            handlelength=1.9,
            borderpad=0.35,
            handletextpad=0.45,
            columnspacing=1.3,
        )
    target = here.parents[1] / "output"
    target.mkdir(exist_ok=True)
    name = {
        "02_mesh": "03_mesh",
        "03_species": "04_species",
        "04_current": "05_current",
        "05_gains": "07_gains",
        "06_history": "08_history",
    }.get(name, name)
    fig.savefig(
        target / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.085 if name == "05_current" else 0.047 if name == "04_species" else 0.03,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def line(label, c, ls="-", **kw):
    return Line2D([], [], label=label, color=c, ls=ls, **kw)


def load_axis(ax):
    ax.set(
        xlim=(0.15, 0.40),
        xticks=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
        xlabel=r"Current density (A cm$^{-2}$)",
    )


def band(ax, lo, hi, c, bg, hatch="", ls="-"):
    assert len(lo) == 40 and np.all(lo <= hi)
    ax.fill_between(
        np.arange(24, 65) / 160,
        np.r_[lo, lo[-1]],
        np.r_[hi, hi[-1]],
        step="post",
        facecolor=mpl.colors.to_rgba(bg, 0.58 if hatch == "////" else 1),
        edgecolor=c,
        lw=0.75,
        hatch=hatch,
        ls=ls,
    )


def principle():
    problem, exact = designed(0.4, 0.05, 0.217)
    v, info = solve(problem, 32)
    assert info["variables"] == 16 and 0.3978 < info["bound"] < 0.3979
    # Local balances on each span use the independent 64-point rule.
    z, w = np.polynomial.legendre.leggauss(64)
    knots = np.arange(33) / 32
    u = (np.arange(32)[:, None] + 0.5 * (1 + z)) / 32
    flux = v(knots) - 0.05 * v(knots, 1)
    g = flux - 1 + np.r_[0.0, np.cumsum(source(problem, u, v(u))[0] @ w / 64)]
    assert abs(g[-1]) < 3.5e-9 and 0.00155 < max(abs(np.diff(g))) < 0.00157
    x = np.linspace(0, 0.5, 1001)
    J = exact(x) + 0.05 * (2 / 0.6) * exact(0.0) / 0.217 * (np.maximum(0.217 - x, 0.0) / 0.217) ** (
        2 / 0.6 - 1
    )
    fig, l, r = panels("Depletion and support", "Cancellation across spans", 2.24)
    fig.subplots_adjust(top=0.97, bottom=0.31)
    l.axvspan(info["bound"], 0.50, color="#e0e9ee", lw=0)
    l.axvline(info["bound"], color=ink, ls="--", lw=0.85)
    l.axvline(0.217, color=teal, ls=":", lw=1.1)
    l.plot(x, J, c=blue, lw=1.55)
    l.plot(x, exact(x), c=rust, ls="--", lw=1.55)
    l.text(0.079, 0.67, "Flux " + r"$J$", color=blue)
    l.text(0.089, 0.36, "Field " + r"$u$", color=rust)
    l.text(0.228, 0.85, r"$x_f$", color=teal)
    l.text(0.41, 0.85, r"$\ell$", color=ink)
    l.set(ylabel="Fraction of inlet supply", ylim=(-0.035, 1.035), yticks=[0, 0.25, 0.5, 0.75, 1])
    r.axhline(0, color=ink, lw=0.6)
    r.fill_between(knots[:17], 0, 1000 * g[:17], color=light, alpha=0.85)
    r.plot(knots[:17], 1000 * g[:17], color=blue, marker="o", ms=3.4, mfc="white", lw=1.25)
    r.set(
        ylabel=r"Cumulative defect $10^3G$", ylim=(-2.8, 0.28), yticks=[-2.5, -2, -1.5, -1, -0.5, 0]
    )
    r.annotate(
        "Largest change",
        xy=(0.203, -1.77),
        xytext=(0.26, -2.25),
        size=7.15,
        arrowprops=dict(arrowstyle="-", lw=0.75, color=ink),
    )
    for ax in (l, r):
        ax.set(xlim=(0, 0.5), xticks=np.arange(6) / 10, xlabel=r"Axial position $x$")
    save(fig, "01_front")


def adaptation():
    fig, l, r = panels("Error over five feeds", "Refinement at 10 sccm", 2.55)
    df = pd.read_csv(here / "comparison.csv")
    df["error"] = df[["u32768", "J32768"]].max(axis=1)
    b = pd.read_csv(here / "refine.csv").query("target==.0001 and flow==10")
    for ax, tol in [(l, 1e-3), (r, 1e-4)]:
        ax.set_yscale("log")
        ax.set_xlabel("Mesh intervals")
        ax.axhline(tol, c=ink, ls=(0, (1.5, 2)), lw=1)
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    for method, c, mark in [("spline", blue, "o"), ("FV4", rust, "s")]:
        for moved, pad, ls in [(0, 0, "--"), (0.25, 4, "-")]:
            style = dict(marker=mark, color=c, ls=ls, mfc=c if moved else "white", ms=3.3, lw=1.15)
            sub = df.query("method==@method and r==@moved and N>=32").groupby("N").error
            assert (sub.count() == 5).all()
            l.plot(sub.max().index, sub.max(), **style)
            z = b[(b.method == method) & (b["pad"] == pad)].sort_values("level")
            r.plot(z.N, z.indicator, **style)
    l.set(
        xscale="log",
        ylim=(3e-6, 0.14),
        ylabel=r"Largest error $E$",
        yticks=10.0 ** np.arange(-5, 0),
    )
    l.set_xticks([32, 64, 128, 256, 512], labels=["32", "64", "128", "256", "512"])
    l.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    r.set(
        ylim=(1e-5, 0.5),
        xticks=[32, 42, 52, 62, 72],
        ylabel=r"Defect range $S_J$",
        yticks=10.0 ** np.arange(-5, 0),
    )
    save(
        fig,
        "02_mesh",
        [
            line("Spline", blue, marker="o"),
            line("FV4", rust, marker="s"),
            line("Uniform / local", ink, "--"),
            line("Moved / patch", ink),
        ],
    )


def coupled():
    keys = "model temp flow rn rh rw n r".split()
    t = pd.read_csv(here / "companion.csv").merge(
        pd.read_csv(here / "filtered_flux.csv"),
        on=keys,
        validate="1:1",
        suffixes=("_comp", "_global"),
    )
    gap = t.merge(
        pd.read_csv(here / "hydrogen_gap.csv"),
        on=keys,
        validate="1:1",
        suffixes=("_comp", "_global"),
    )
    fig, (l, r) = plt.subplots(1, 2, figsize=(5.72, 2.42), gridspec_kw={"width_ratios": [1.32, 1]})
    fig.subplots_adjust(left=0.012, right=0.98, bottom=0.30, top=0.817, wspace=0.46)
    for ax, title in zip(
        (l, r), ["(a)  Cases certified on 512 intervals", r"(b)  Moved grid, $d_H/d_A=0.25$"]
    ):
        ax.annotate(
            title,
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -48),
            textcoords="offset points",
            ha="center",
            va="top",
            weight="normal",
            size=8,
        )
    l.set(xlim=(0, 9.6), ylim=(6.72, -0.5))
    l.axis("off")

    def cell(x, y, label, color=ink, em=False):
        l.text(
            x,
            y,
            label,
            color=color,
            ha="center",
            va="center",
            weight="bold" if em else "normal",
            size=7.8,
        )

    for x, name in zip([1.5, 4.77, 8.02], ["Ratios to $d_A$", "Uniform", "Moved"]):
        cell(x, -1.95, name)
    xx = [0.5, 1.5, 2.5, 3.75, 4.77, 5.79, 7, 8.02, 9.04]
    for x, name in zip(xx, [r"$d_N$", r"$d_H$", r"$d_W$"] + ["G", "L", "C"] * 2):
        cell(x, -0.97, name, teal if name == "C" else ink, name == "C")
    for i in [0, 2, 4]:
        l.axhspan(i - 0.5, i + 0.5, color="#eef4f6", lw=0)
    l.axhspan(5.5, 6.68, color="#deefec", lw=0)
    ratios = [(1, 0.5, 2), (1, 2, 0.5), (0.5, 2, 1.5), (2, 0.5, 1.5), (0.25, 4, 2), (4, 0.25, 2)]
    for i, key in enumerate(ratios + [None]):
        sub = t if key is None else t[(t[["rn", "rh", "rw"]] == key).all(axis=1)]
        if key:
            for x, val in zip(xx, key):
                cell(x, i, f"{val:g}")
        else:
            cell(1.5, 6.05, "All cases", ink, True)
        for col, power in [(3, 0), (6, 0.25)]:
            part = sub[sub.r == power]
            assert len(part) == (120 if key is None else 20)
            for j, metric in enumerate(("B_global", "directed_B", "upper")):
                cell(
                    xx[col + j],
                    i if key else 6.05,
                    str((part[metric] <= 1.0e6).sum()),
                    teal if j == 2 else ink,
                    j == 2 or not key,
                )
    l.axhline(-0.49, color="#80929b", lw=0.6)
    for x in [3.12, 6.4]:
        l.axvline(x, color="#b7c8ce", lw=0.55)
    r.set(yscale="log", ylim=(5.5e-5, 1.25e-2), yticks=[1e-4, 1e-3, 1e-2], xlim=(-0.55, 10))
    r.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    r.axhline(1.0e-3, ls=":", lw=1, color=ink)
    r.axvline(4.72, lw=0.6, color="#a4b8bf")
    for i, temperature in enumerate((700, 800)):
        part = gap[gap.temp == temperature].groupby("flow")
        x = np.arange(5) + 5.45 * i
        r.plot(x, part.floor.min() / 1.0e9, "s--", ms=4, mfc="white", color=rust, lw=1)
        r.plot(x, part.upper.max() / 1.0e9, "o-", ms=3.8, color=teal, lw=1.2)
        r.text(
            0.24 + i * 0.52,
            -0.34,
            str(temperature) + " °C",
            transform=r.transAxes,
            ha="center",
            size=7.8,
        )
    r.set_xticks(
        np.r_[np.arange(5), np.arange(5) + 5.45], ["10", "20", "50", "100", "200"] * 2, rotation=49
    )
    r.tick_params(axis="x", labelsize=6.9, pad=0.6)
    r.set_ylabel("Bound (dimensionless)", labelpad=0.45, fontsize=7.55)
    r.text(0.5, -0.468, "Ammonia feed (sccm)", transform=r.transAxes, ha="center", size=7.8)
    r.legend(
        handles=[
            line("L lower limit", rust, "--", marker="s", mfc="white"),
            line("C upper limit", teal, marker="o"),
        ],
        ncol=2,
        bbox_to_anchor=(0.49, 1.105),
        loc="lower center",
        frameon=False,
        handlelength=1.6,
        borderpad=0,
        handletextpad=0.48,
        columnspacing=1.1,
    )
    save(fig, "03_species")


def decisions():
    df = pd.read_csv(here / "joint_bands.csv")
    assert len(df) == 3520 and ((df.plain_hi - df.plain_lo) > (df.hi - df.lo)).all()
    z = df.query(
        'model=="countertransport" and temp==800 and pct==99 and rn==1 and rh==1 and rw==1'
    ).sort_values("k")
    fig, l, r = panels("One dispersion setting", "All 3,520 comparisons")
    load_axis(l)
    l.set(ylim=(36, 92), yticks=[40, 50, 60, 70, 80, 90], ylabel=r"Minimum $Q_{0.99}$ (sccm)")
    l.axhline(60, ls=":", lw=1.1, color=ink, zorder=4)
    for prefix, c, fill, ls in [("plain_", rust, "#fbe5d5", "--"), ("", blue, light, "-")]:
        band(l, z[prefix + "lo"].to_numpy(), z[prefix + "hi"].to_numpy(), c, fill, ls=ls)
        vals = np.sort((df[prefix + "hi"] - df[prefix + "lo"]).to_numpy())
        n = np.arange(1, len(vals) + 1) / len(vals) * 100
        r.step(np.log1p(vals), n, where="post", color=c, ls=ls, lw=1.6)
        r.plot(np.log1p(np.median(vals)), 50, "o", c=c, ms=4.4)
    r.set_xticks(np.log1p([0, 1, 3, 10, 30, 90]), labels=[0, 1, 3, 10, 30, 90])
    r.set(
        xlim=(-0.06, np.log(92)),
        ylim=(-3, 103),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Interval width (sccm)",
        ylabel="Cumulative share (%)",
    )
    r.text(1.07, 47, "0.94", color=blue, size=7.6)
    r.text(3.23, 39, "21.48", color=rust, size=7.6)
    save(
        fig,
        "04_current",
        [
            line("Shared current", blue),
            line("Separate extrema", rust, "--"),
            line("60 sccm", ink, ":"),
        ],
    )


def gains():
    g = pd.read_csv(here / "history_gains.csv")
    z = pd.read_csv(here / "plateau_gains.csv")
    fig, l, r = panels("50 to 100 sccm", "100 to 200 sccm")
    for ax, k, suffix in [(l, "G1", "50_100"), (r, "G2", "100_200")]:
        load_axis(ax)
        ax.plot(g.j, g["observed_" + k], color=ink, lw=0.85, marker="o", ms=2.5, markevery=5)
        ax.plot(g.j, z["C_" + suffix], color=teal, ls="-.", lw=1.3)
        ax.plot(g.j, g["P_" + k], color=rust, ls="--", lw=1.35)
        ax.plot(g.j, g["H_" + k], color=blue, lw=1.5)
        ax.set_ylabel("Voltage change (mV)")
    l.set(ylim=(4.5, 30.5), yticks=[5, 10, 15, 20, 25, 30])
    r.set(ylim=(-3.5, 6.3), yticks=[-3, 0, 3, 6])
    r.axhline(0, lw=0.85, color=ink, zorder=1)
    save(
        fig,
        "05_gains",
        [
            line("Cell 5", ink, marker="o", ms=2.5),
            line(r"$V_C$", teal, "-."),
            line(r"$V_P$", rust, "--"),
            line(r"$V_{\mathrm{hist}}$", blue),
        ],
    )


def history():
    fig, l, r = panels("Repeat at 100 sccm", "60 sccm at 800 °C", 2.62)
    g = pd.read_csv(here / "history_gains.csv")
    m = pd.read_csv(here / "history_margin.csv")
    for ax in (l, r):
        load_axis(ax)
        ax.axhline(0, lw=0.75, color=ink)
    for temp, c, y in [("700", rust, -10.4), ("800", blue, 19)]:
        l.plot(g.j, g["observed" + temp], lw=1, color=c, marker="o", ms=2.1, markevery=7)
        l.plot(g.j, g["combined" + temp], color=c, lw=1.4, ls="--")
        l.text(
            0.29 if temp == "700" else 0.218, y, temp + " °C", color=c, fontsize=7.7, ha="center"
        )
    l.set(ylabel="Earlier minus main (mV)", ylim=(-12, 23), yticks=[-10, -5, 0, 5, 10, 15, 20])
    r.set(ylabel="99% margin (mV)", ylim=(-26, 11), yticks=[-25, -20, -15, -10, -5, 0, 5, 10])
    handles = [line("Ramps", ink, marker="o", ms=2.1), line("Model", ink, "--")]
    for name, color, face, pattern, label in [
        ("main", blue, light, "", "Main"),
        ("mixed", rust, "#fbe4d4", "////", "Mixed"),
        ("local", ink, "#e8ecef", "...", "Stress test"),
    ]:
        z = m[m["mode"] == name].sort_values("k")
        band(r, z.low.to_numpy() / 1e8, z.high.to_numpy() / 1e8, color, face, pattern)
        handles.append(Patch(facecolor=face, edgecolor=color, hatch=pattern, label=label))
    save(fig, "06_history", handles)


if __name__ == "__main__":
    principle()
    adaptation()
    coupled()
    decisions()
    gains()
    history()
