# Rhodamine B insertion into elliptical carbon nanotube pores

This repository models geometric rejection of a randomly oriented Rhodamine B (RhB) ellipsoid at a carbon nanotube pore entrance. It includes the 3D projection and containment calculation, archived simulation counts, two reproducible passage histograms and a fixed-parameter Monte Carlo experiment.

## Run

Use Python 3.13 with the pinned packages. The commands below use a POSIX shell. The scripts run without a display or external data downloads.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --check
python -m unittest discover -s tests -v
```

Read `results/summary.json` and the vector figures `fixed_geometry.pdf` and `fixed_passages.pdf`. Each plot also has a PNG version. All runs use nanometres for length and probabilities on a 0–1 scale in the tables. Select a different output directory with `--out`.

| Command | Computation |
| --- | --- |
| `python reproduce.py` | Verify the saved scans, retest 4,000 stored configurations and rerun both 100,000-trial histograms. |
| `python reproduce.py --check` | Also run 2,000,000 independent trials at a fixed log mean and produce the two fixed-parameter figures. |
| `python reproduce.py --full --jobs 4` | Also recompute the entire 6,000-point curve from new random draws and compare it with the six archived scans. Allow several minutes or longer, depending on the CPU. |

## Model

1. Draw two independent lengths X with ln(X / 1 nm) normally distributed with mean μ and variance 0.25μ. Sort them to give pore semi-axes a ≥ b. The area-equivalent diameter is 2√(ab).
2. For each pore, sample a center uniformly on the enclosing square [−a,a]², including locations outside the pore. Draw a uniform 3D rotation using a unit quaternion. RhB full principal diameters are 1.75, 1.49 and 0.79 nm.
3. Project the rotated ellipsoid onto the entrance plane by eliminating the axial coordinate from the quadratic form (Schur complement). Sample equally spaced eccentric angles around the projected ellipse. Accept if every tested point satisfies (x/a)² + (y/b)² ≤ 1 + 10⁻¹². The discrete perimeter approximates continuous containment.
4. Estimate rejection as one minus the accepted fraction. Each sampled pore receives one trial. The counts describe geometric insertion under equal sampling of pores. They do not predict hydrodynamic flux, molecular reorientation after contact or solute–wall interactions.

## Fixed-parameter result

For μ = 0.03113402233705618, the fixed run gives **116,010 accepted out of 2,000,000** and **94.1995% rejection** (95% Wilson interval 94.1670–94.2318%). The mean equivalent diameter is 2.0674 nm. The 20,000 largest pores by equivalent diameter account for 2,337 acceptances, or 2.01% of all accepted insertions. The interval measures Monte Carlo sampling uncertainty conditional on the model.

The fixed run uses NumPy's default generator with seed 20261230, blocks of 4,096 and 256 perimeter points. The illustrative single-pore map uses a = 1.08 nm and b = 0.98 nm with 1,600 placements and seed 20261231. For the pooled curve, each plotted coordinate averages 100 consecutive grid points across six equal-size scans. The scatter of individual estimates remains available in `curves.csv`.

## Reproduction of earlier runs

| Input in `reference/` | Meaning | Expected result |
| --- | --- | --- |
| `scans.csv` | Accepted counts per 5,000 draws at each of 6,000 equally spaced log means from 0.001 through 0.1, with 256 perimeter points | 30 million insertions per column, excluding the grid column |
| `ensemble.csv` | Center, pore axes, projected diameters, angle in radians, normalized center and outcome at μ ≈ 0.0315631 | 254 accepted among 4,000 stored trials |
| `histogram_november.csv` | μ = 0.031134, body axes in x, y, z order (1.49, 1.75, 0.79) nm | 5,769 accepted among 100,000, all 40 bin counts matched |
| `histogram_march.csv` | μ = 0.05823, body axes in x, y, z order (1.75, 1.49, 0.79) nm | 6,374 accepted among 100,000, all 40 bin counts matched |

Both historical histograms use seed 12345, blocks of 16,384 and 96 perimeter points. The two axis orders describe the same ellipsoid under uniform rotation. They assign different orientations to a given random draw. Bins span the observed diameter range in 40 equal widths. A pass rate is passes divided by trials in the bin. The historical plots display Wilson interval midpoints. The fixed-parameter plot shows raw rates with 95% Wilson intervals. Rate panels omit bins with fewer than 20 trials and the CSVs retain every bin.

The original grid seeds were not recorded. The archive stores counts so the original curves can be recovered exactly. The November and March scans are the two retained local curves. Four additional repeats use the same grid and trial counts. The historical marker selects the largest grid value whose **observed** rejection is at least 95%. It identifies a realization-dependent point. Use independent fixed-parameter trials to estimate the rejection probability at that point. For example, the November scan selected μ ≈ 0.031134 (95.12% in 5,000 trials), and the March scan selected μ ≈ 0.037422 (95.10% in 5,000 trials).

`archived_geometry` combines the analytical axis-length density, the near-median subset of the saved ensemble and the March scan. The subset includes 1,091 events whose two axes are each within 5% of their medians. The ellipse outlines the median geometry. Figures are redrawn from numerical results and can vary slightly with fonts and software versions.

## Independent scan benchmark

The 30-million-trial rerun used seed 20261229. The table compares the 6,000 rejection estimates point by point. A percentage point (pp) is an absolute change in a probability expressed in percent. The relative column divides each absolute difference by the corresponding archived probability before averaging.

| Reference | Mean absolute difference | Mean relative absolute difference | Maximum absolute difference | Within 1 pp |
| --- | ---: | ---: | ---: | ---: |
| November | 0.3892 pp | 0.4155% | 1.88 pp | 5,791 / 6,000 |
| March | 0.3815 pp | 0.4072% | 1.72 pp | 5,765 / 6,000 |

The independent scan yielded 94.20% at grid index 1826. Its own last qualifying index was 1941 (μ ≈ 0.033032). The full command compares freshly computed counts to the separate benchmark file `reference/seeded_scan.csv` and reports how many match. The benchmark is excluded from the six-curve pooled plot. Random seeds, NumPy version and floating-point libraries can affect replication.

## Implementation and checks

- `scan.py` contains the original scalar simulation and parallel scan functions from `pore_mc_6.py`. The full scan uses seed 20261229 to generate one seed per grid point before distributing jobs. Worker count does not change the draw order.
- `passages.py` isolates the vectorized square-placement path from `pore_pass_square_viz.py`. It preserves the draw order of the two historical histogram runs. `reproduce.py` performs the checks and writes CSV and JSON results. `figures.py` renders the panels.
- `tests/test_model.py` checks the projected ellipse against an independent matrix identity, boundary containment, deterministic parallel execution, both sets of histogram counts, the saved ensemble and the scan markers.
- The full run reports mean absolute differences in percentage points, mean absolute relative differences in percent, root mean squared differences in percentage points and the number of grid points agreeing within one percentage point. Each comparison uses the historical rejection estimate as the reference. These summarize agreement between simulations, not accuracy against experimental measurements.

## Credit

Gaurav Sharma prepared this implementation and the simulation runs. The modeling work involved James Elliott and Adam Boies. Citation metadata are in `CITATION.cff`.
