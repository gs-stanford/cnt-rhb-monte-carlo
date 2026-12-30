"""Batch implementation of the square-placement experiment.

Extracted from pore_pass_square_viz.py. One randomly oriented probe per pore.
The body axes are in x, y, z order. The draw order, block size and boundary
sampling affect exact replication of the historical bin counts.
"""

import numpy as np


def _random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    u1 = rng.random(n)
    u2 = rng.random(n)
    u3 = rng.random(n)
    q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)
    x, y, z, w = q1, q2, q3, q4
    xx, yy, zz, ww = x * x, y * y, z * z, w * w
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ww + xx - yy - zz
    R[:, 0, 1] = 2.0 * (xy - zw)
    R[:, 0, 2] = 2.0 * (xz + yw)
    R[:, 1, 0] = 2.0 * (xy + zw)
    R[:, 1, 1] = ww - xx + yy - zz
    R[:, 1, 2] = 2.0 * (yz - xw)
    R[:, 2, 0] = 2.0 * (xz - yw)
    R[:, 2, 1] = 2.0 * (yz + xw)
    R[:, 2, 2] = ww - xx - yy + zz
    return R


def _project_ellipsoid_matrix_2d(R: np.ndarray, inv_r2: np.ndarray) -> np.ndarray:
    Q = np.einsum("...ik,kj,...lj->...il", R, np.diag(inv_r2), R)  # (...,3,3)
    A = Q[..., :2, :2]
    b = Q[..., :2, 2][..., None]  # 2×1
    c = Q[..., 2, 2][..., None, None]  # 1×1
    S = A - (b @ np.swapaxes(b, -1, -2)) / c
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    return S


def simulate(mu, axes, trials=100_000, seed=12345, boundary=96, block=16384):
    """Return equivalent diameters and one Boolean per insertion."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(0.25 * mu)
    u = rng.lognormal(mu, sigma, trials)
    v = rng.lognormal(mu, sigma, trials)
    major = np.maximum(u, v)
    minor = np.minimum(u, v)
    radii = np.asarray(axes) * 0.5
    inv_r2 = 1.0 / (radii * radii)
    angles = np.linspace(0.0, 2.0 * np.pi, boundary, endpoint=False)
    circle = np.vstack([np.cos(angles), np.sin(angles)])
    passed = np.empty(trials, dtype=bool)
    for start in range(0, trials, block):
        part = slice(start, min(start + block, trials))
        a, b = major[part], minor[part]
        n = len(a)
        rotations = _random_rotations(n, rng)
        shape = _project_ellipsoid_matrix_2d(rotations, inv_r2)
        x = (2.0 * rng.random(n) - 1.0) * a
        y = (2.0 * rng.random(n) - 1.0) * a
        values, vectors = np.linalg.eigh(shape)
        transform = vectors * (1.0 / np.sqrt(values))[:, None, :]
        points = np.einsum("bij,jm->bim", transform, circle)
        px = points[:, 0] + x[:, None]
        py = points[:, 1] + y[:, None]
        q = (px * px) / (a[:, None] ** 2) + (py * py) / (b[:, None] ** 2)
        passed[part] = np.all(q <= 1.0 + 1e-12, axis=1)
    return 2.0 * np.sqrt(major * minor), passed
