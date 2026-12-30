"""Draw archived and fixed-parameter results without reading any manuscript files."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

BLUE = "#155885"
GOLD = "#c95113"
GRAY = "#526675"
DATA = Path(__file__).resolve().parent / "reference"


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#182d3b",
            "axes.edgecolor": "#516473",
            "xtick.color": "#314654",
            "ytick.color": "#314654",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
        }
    )


def panel(ax, letter):
    ax.text(-0.15, 1.04, letter, weight="bold", transform=ax.transAxes, fontsize=15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4ebef", lw=0.65)


def save(fig, out, name):
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def size_density(ax, mu):
    # Full axis associated with an unordered draw, before sorting the pore axes.
    sigma = np.sqrt(0.25 * mu)
    d = np.linspace(1.23, 3.05, 500)
    pdf = np.exp(-0.5 * (np.log(d / 2) - mu) ** 2 / sigma**2) / (d * sigma * np.sqrt(2 * np.pi))
    ax.fill_between(d, pdf, color=BLUE, alpha=0.17)
    ax.plot(d, pdf, color=BLUE, lw=1.7)
    for dim, color in [(1.49, GOLD), (1.75, "#337553")]:
        ax.axvline(dim, color=color, ls="--", lw=1.3, label=f"{dim:.2f} nm")
    ax.legend(loc="upper right", title="RhB axes", title_fontsize=9)
    ax.set(
        xlabel="Pore axis length (nm)",
        ylabel="Probability density (nm$^{-1}$)",
        xlim=(1.25, 3.05),
        ylim=(0, None),
    )


def draw_events(ax, rows, a, b):
    ok = rows[:, 0].astype(bool)
    for y, label, color in [(False, "Rejected", BLUE), (True, "Accepted", GOLD)]:
        ax.scatter(
            rows[ok == y, 3],
            rows[ok == y, 4],
            s=5 if y else 3,
            c=color,
            alpha=0.9 if y else 0.35,
            edgecolors="none",
            label=label,
        )
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(a * np.cos(t), b * np.sin(t), color="#142931", lw=1.5)
    ax.set(
        aspect="equal",
        xlabel="Center x (nm)",
        ylabel="Center y (nm)",
        xlim=(-1.23, 1.23),
        ylim=(-1.23, 1.23),
    )
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        markerscale=2,
        columnspacing=0.8,
        handletextpad=0.1,
    )


def scan_plot(out, curves, fixed):
    grid = np.linspace(0.001, 0.1, 6000)
    fig = plt.figure(figsize=(9, 7.1))
    g = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], wspace=0.35, hspace=0.52)
    ax1, ax2, ax3 = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1]), fig.add_subplot(g[1, :])
    if fixed:
        m = fixed["mu_ln"]
        # One illustrative pore with a fixed shape, new orientations and centers.
        # Use saved model routines for the projection and the perimeter test.
        from scan import ellipse_boundary_points, inside_pore, sample_projected_probe

        a, b = 1.08, 0.98
        rng = np.random.default_rng(20261231)
        rows = []
        for _ in range(1600):
            x, y = rng.uniform(-a, a, 2)
            minor, major, angle = sample_projected_probe(1.49, 1.75, 0.79, rng)
            pts = ellipse_boundary_points(major / 2, minor / 2, angle, 256, (x, y))
            rows.append([int(inside_pore(pts, a, b)), a, b, x, y])
        rows = np.asarray(rows)
        np.savetxt(
            out / "example_pore.csv",
            rows,
            delimiter=",",
            header="passed,a_nm,b_nm,x_nm,y_nm",
            comments="",
        )
    else:
        m = grid[1852]
        rows = np.loadtxt(DATA / "ensemble.csv", delimiter=",", skiprows=1)
        a, b = np.median(rows[:, 1:3], axis=0)
        rows = rows[(abs(rows[:, 1] - a) <= 0.05 * a) & (abs(rows[:, 2] - b) <= 0.05 * b)]
    size_density(ax1, m)
    draw_events(ax2, rows, a, b)
    panel(ax1, "a")
    panel(ax2, "b")
    ax2.grid(False)
    ax3.text(-0.065, 1.04, "c", weight="bold", transform=ax3.transAxes, fontsize=15)
    ax3.grid(axis="y", color="#e4ebef", lw=0.65)
    if fixed:
        # Pool equal-sized observations from 6 scans and 100 adjacent grid points.
        x = grid.reshape(-1, 100).mean(axis=1)
        y = np.stack(list(curves.values())).reshape(len(curves), -1, 100).mean(axis=(0, 2))
        ax3.plot(x, y, "o-", color=BLUE, lw=1.5, ms=3, label="Pooled scan")
        ax3.axvline(m, color=GRAY, lw=1, ls="--")
        ax3.scatter(
            m, fixed["rejection"], s=42, color=GOLD, zorder=5, label="Independent estimate"
        )
        ax3.annotate(
            f"{100 * fixed['rejection']:.2f}%",
            (m, fixed["rejection"]),
            xytext=(8, 8),
            textcoords="offset points",
            color=GOLD,
        )
        ax3.legend(loc="upper right")
        np.savetxt(
            out / "pooled.csv",
            np.column_stack([x, y]),
            delimiter=",",
            header="mean_mu_ln,mean_rejection",
            comments="",
        )
    else:
        p = curves["march"]
        ax3.scatter(grid, p, color=BLUE, alpha=0.45, s=3)
        ax3.axhline(0.95, color=GRAY, lw=1, ls="--")
        ax3.axvline(grid[np.flatnonzero(p >= 0.95)[-1]], color=GOLD, lw=1, ls="--")
    ax3.set(
        xlabel=r"Log-scale mean $\mu_{\mathrm{ln}}$",
        ylabel="Rejection probability",
        xlim=(0, 0.101),
    )
    ax3.yaxis.set_major_formatter(PercentFormatter(1, 1))
    save(fig, out, "fixed_geometry" if fixed else "archived_geometry")


def bin_plot(out, name):
    h = np.genfromtxt(out / f"{name}.csv", names=True, delimiter=",")
    centers = (h["left_nm"] + h["right_nm"]) / 2
    width = np.diff(centers)[0]
    n, k = h["pores"], h["passes"]
    fig, panels = plt.subplots(2, 2, figsize=(9.4, 6.9))
    fig.subplots_adjust(wspace=0.32, hspace=0.49)
    a, b, c, d = panels.flat
    for label, ax in zip("abcd", panels.flat):
        panel(ax, label)
        ax.set(xlabel="Equivalent diameter (nm)", xlim=(h["left_nm"][0], h["right_nm"][-1]))
    a.bar(centers, n, width=width * 0.96, color=BLUE)
    a.set_ylabel("Pores")
    b.bar(centers, k, width=width * 0.96, color=GOLD)
    b.set_ylabel("Accepted insertions")
    for ax in [a, b]:
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.ticklabel_format(axis="y", style="plain")
        ax.yaxis.set_major_formatter("{x:,.0f}")
    mask = n >= 20
    if name == "fixed":
        y = h["rate"][mask]
        c.errorbar(
            centers[mask],
            y,
            yerr=[y - h["lower_95"][mask], h["upper_95"][mask] - y],
            color=BLUE,
            ecolor="#87a6b9",
            fmt="o",
            ms=3,
            lw=1,
            capsize=2,
        )
        c.set_ylabel("Passage probability")
    else:
        c.bar(centers[mask], h["wilson_midpoint"][mask], width=0.96 * width, color=BLUE)
        c.set_ylabel("Wilson midpoint")
    c.set_ylim(bottom=-0.005 if name == "fixed" else 0)
    c.yaxis.set_major_formatter(PercentFormatter(1, 0))
    if name == "fixed":
        d.plot(centers, n / n.sum(), color=BLUE, lw=1.8, label="Pores")
        d.plot(centers, k / k.sum(), color=GOLD, lw=1.8, label="Passes")
        d.set_ylabel("Share of total")
        d.yaxis.set_major_formatter(PercentFormatter(1, 0))
    else:
        d.bar(centers + 0.25 * width, n, width=0.45 * width, color=BLUE, label="Pores")
        d.bar(centers - 0.25 * width, k, width=0.45 * width, color=GOLD, label="Passes")
        d.set_ylabel("Count")
    d.set_ylim(bottom=0)
    d.legend(loc="upper right")
    save(fig, out, name + "_passages")


def render(out, curves, result):
    style()
    scan_plot(out, curves, None)
    for name in ("march", "november"):
        bin_plot(out, name)
    if "fixed" in result:
        scan_plot(out, curves, result["fixed"])
        bin_plot(out, "fixed")
