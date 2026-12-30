import tempfile
import unittest
from pathlib import Path

import numpy as np
import passages
import reproduce
import scan


class Geometry(unittest.TestCase):
    def test_projection_recovers_axes_and_rotation(self):
        short, long, psi = scan._project_ellipsoid_xy(0.875, 0.745, 0.395, np.eye(3))
        np.testing.assert_allclose([short, long, np.sin(psi)], [1.49, 1.75, 0], atol=1e-14)
        r = passages._random_rotations(80, np.random.default_rng(77))
        np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-14)
        radii = np.array(reproduce.AXES) / 2
        s = passages._project_ellipsoid_matrix_2d(r, 1 / radii**2)
        # Independent support-function calculation for an orthogonal projection.
        w = r[:, :2] * radii
        np.testing.assert_allclose(np.linalg.inv(s), w @ w.transpose(0, 2, 1), atol=1e-13)
        for mat, proj in zip(r, s):
            short, long, psi = scan._project_ellipsoid_xy(*radii, mat)
            u = np.array([np.cos(psi), np.sin(psi)])
            np.testing.assert_allclose(proj @ u, u * (2 / long) ** 2, atol=1e-13)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(proj), (2 / np.array([long, short])) ** 2
            )

    def test_seeded_grid_subset(self):
        saved = np.loadtxt(reproduce.DATA / "seeded_scan.csv", skiprows=1, delimiter=",")
        np.testing.assert_array_equal(saved[:, 0], reproduce.GRID)
        gen = np.random.default_rng(reproduce.SEED)
        seeds = gen.integers(0, 2**31 - 1, len(saved))
        for index in (0, 1826, 1941, 2207, 5999):
            mu, expected = saved[index]
            rate = scan.insertion_proportion(
                1.49,
                1.75,
                0.79,
                mu,
                np.sqrt(0.25 * mu),
                5000,
                256,
                np.random.default_rng(seeds[index]),
            )
            self.assertEqual(round(rate * 5000), expected)

    def test_offset_circle(self):
        for x, inside in [(0.49, True), (0.5, True), (0.51, False)]:
            circle = scan.ellipse_boundary_points(0.5, 0.5, 0, 256, (x, 0))
            self.assertEqual(scan.inside_pore(circle, 1, 1), inside)

    def test_seed_and_worker_count(self):
        def small(jobs):
            return scan.mu_scan_loglink_parallel(
                reproduce.GRID[:4], 0.25, 1.49, 1.75, 0.79, 100, 256, reproduce.SEED, jobs
            )

        np.testing.assert_array_equal(small(1), small(2))

    def test_binned_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            counts = reproduce.verify_histograms(Path(tmp))
            self.assertEqual(counts["march"]["passes"], 6374)
            self.assertEqual(counts["november"]["passes"], 5769)

    def test_ensemble(self):
        self.assertEqual(reproduce.verify_ensemble()["passes"], 254)

    def test_reference_grid(self):
        p = reproduce.archived_scans()
        self.assertEqual(reproduce.last_qualifying(p["november"])["index"], 1826)
        self.assertEqual(reproduce.last_qualifying(p["march"])["index"], 2207)
        self.assertIsNone(reproduce.last_qualifying(np.array([0.91, 0.93])))


if __name__ == "__main__":
    unittest.main()
