"""Reproduce saved insertion counts and run independent Monte Carlo checks."""

import argparse
import csv
import json
from pathlib import Path

import figures
import numpy as np
import passages
import scan

DATA = Path(__file__).resolve().parent / "reference"
GRID = np.linspace(0.001, 0.1, 6000)
MU = float(GRID[1826])
AXES = (1.75, 1.49, 0.79)  # x, y, z, in nm
TRIALS = 5000
SEED = 20261229
HISTOGRAMS = {
    "november": (0.031134, (1.49, 1.75, 0.79)),
    "march": (0.05823, AXES),
}


def wilson(k, n):
    """Two-sided 95% Wilson score interval, including its midpoint."""
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return mid - half, mid, mid + half


def histogram(d, passed, path):
    counts, edges = np.histogram(d, bins=40)
    hits, _ = np.histogram(d[passed], bins=edges)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "left_nm",
                "right_nm",
                "pores",
                "passes",
                "rate",
                "lower_95",
                "wilson_midpoint",
                "upper_95",
            ]
        )
        for lo, hi, n, k in zip(edges[:-1], edges[1:], counts, hits):
            vals = [k / n, *wilson(k, n)] if n else [""] * 4
            writer.writerow([lo, hi, n, k, *vals])
    return edges, counts, hits


def verify_histograms(out):
    results = {}
    for name, (mu, axes) in HISTOGRAMS.items():
        d, ok = passages.simulate(mu, axes)
        edges, counts, hits = histogram(d, ok, out / f"{name}.csv")
        ref = np.genfromtxt(DATA / f"histogram_{name}.csv", names=True, delimiter=",")
        np.testing.assert_allclose(edges[:-1], ref["bin_left"], atol=5.1e-9, rtol=0)
        np.testing.assert_allclose(edges[1:], ref["bin_right"], atol=5.1e-9, rtol=0)
        np.testing.assert_array_equal(counts, ref["tubes_count"])
        np.testing.assert_array_equal(hits, ref["pass_count"])
        results[name] = {
            "mu_ln": mu,
            "axes_nm": axes,
            "matched_bins": len(counts),
            "trials": len(ok),
            "passes": int(ok.sum()),
            "rejection": 1 - ok.mean(),
        }
    return results


def verify_ensemble():
    # These stored rows include the projected ellipse and center for each trial.
    events = np.loadtxt(DATA / "ensemble.csv", delimiter=",", skiprows=1)
    np.testing.assert_equal(events.shape, (4000, 10))
    np.testing.assert_allclose(events[:, 3:5] / events[:, 1:3], events[:, 8:10])
    for success, a, b, x, y, psi, minor, major, _, _ in events:
        pts = scan.ellipse_boundary_points(major / 2, minor / 2, psi, 256, (x, y))
        if scan.inside_pore(pts, a, b) != bool(success):
            raise ValueError("Stored insertion and boundary test disagree")
    medians = np.median(events[:, 1:3], axis=0)
    group = np.all(abs(events[:, 1:3] - medians) <= 0.05 * medians, axis=1)
    return {
        "events": len(events),
        "passes": int(events[:, 0].sum()),
        "median_axes_nm": medians.tolist(),
        "displayed": int(group.sum()),
        "displayed_passes": int(events[group, 0].sum()),
    }


def last_qualifying(p):
    # Historical selection rule. This is a statistic of one finite random scan.
    idx = np.flatnonzero(p >= 0.95)
    if not idx.size:
        return None
    i = int(idx[-1])
    return {"index": i, "mu_ln": float(GRID[i]), "rejection": float(p[i])}


def archived_scans():
    raw = np.genfromtxt(DATA / "scans.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(raw["mu_ln"], GRID)
    return {key: 1 - raw[key] / TRIALS for key in raw.dtype.names[1:]}


def verify_scans(out, curves):
    summary = {name: last_qualifying(p) for name, p in curves.items()}
    # The first two grid files and their original JSON summaries are independent
    # of the seeded run. Guard against a change to the historical selection rule.
    for key, index, rate in [("november", 1826, 0.9512), ("march", 2207, 0.951)]:
        np.testing.assert_equal(summary[key]["index"], index)
        np.testing.assert_allclose(summary[key]["rejection"], rate, atol=1e-14, rtol=0)
    for name, p in curves.items():
        summary[name]["rejection_at_index_1826"] = float(p[1826])
    np.savetxt(
        out / "curves.csv",
        np.column_stack([GRID, *curves.values()]),
        delimiter=",",
        header="mu_ln," + ",".join(curves),
        comments="",
    )
    return summary


def fixed_check(out):
    # New draws at one fixed parameter, independent of the grid search.
    d, passed = passages.simulate(
        MU, AXES, trials=2_000_000, seed=20261230, boundary=256, block=4096
    )
    histogram(d, passed, out / "fixed.csv")
    n = len(d)
    nr = n - int(passed.sum())
    lo, _, hi = wilson(nr, n)
    cutoff = np.quantile(d, 0.99)
    tail = d >= cutoff
    return {
        "mu_ln": MU,
        "trials": n,
        "passes": int(passed.sum()),
        "rejection": nr / n,
        "interval_95": [lo, hi],
        "mean_deq_nm": float(d.mean()),
        "p99_deq_nm": float(cutoff),
        "top_one_percent_pores": int(tail.sum()),
        "top_one_percent_passes": int(passed[tail].sum()),
        "top_one_percent_share": float(passed[tail].sum() / passed.sum()),
    }


def full_scan(out, curves, jobs):
    p = 1 - scan.mu_scan_loglink_parallel(
        GRID,
        0.25,
        A=1.49,
        B=1.75,
        C=0.79,
        n_trials_per_mu=TRIALS,
        boundary_pts=256,
        seed=SEED,
        jobs=jobs,
        com_mode="square",
    )
    np.savetxt(
        out / "independent.csv",
        np.column_stack([GRID, p]),
        delimiter=",",
        header="mu_ln,rejection",
        comments="",
    )
    stats = compare(p, curves)
    recorded = np.loadtxt(DATA / "seeded_scan.csv", skiprows=1, delimiter=",")
    np.testing.assert_array_equal(recorded[:, 0], GRID)
    stats["same_seed_matched_points"] = int(
        np.count_nonzero(np.rint((1 - p) * TRIALS) == recorded[:, 1])
    )
    return stats


def compare(p, curves):
    diffs = {}
    for name, ref in curves.items():
        delta = 100 * np.abs(p - ref)
        diffs[name] = {
            "mean_absolute_pp": float(delta.mean()),
            "maximum_absolute_pp": float(delta.max()),
            "mean_absolute_relative_percent": float((delta / ref).mean()),
            "rmse_pp": float(np.sqrt(np.mean(delta**2))),
            "within_one_pp": int(np.count_nonzero(delta <= 1 + 1e-12)),
        }
    return {
        "seed": SEED,
        "last_qualifying": last_qualifying(p),
        "trials": len(p) * TRIALS,
        "differences": diffs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--check", action="store_true", help="also run two million independent trials"
    )
    parser.add_argument(
        "--full", action="store_true", help="also repeat the 30 million trial scan and fixed check"
    )
    parser.add_argument("--jobs", type=int, default=4, help="parallel workers for --full")
    args = parser.parse_args()
    out = args.out
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out.mkdir(parents=True, exist_ok=True)
    curves = archived_scans()
    result = {
        "scans": verify_scans(out, curves),
        "ensemble": verify_ensemble(),
        "histograms": verify_histograms(out),
    }
    if args.check or args.full:
        result["fixed"] = fixed_check(out)
    if args.full:
        result["fresh_scan"] = full_scan(out, curves, args.jobs)
    figures.render(out, curves, result)
    text = json.dumps(result, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
