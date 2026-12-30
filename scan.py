"""Original scalar 3D insertion and scan routines from pore_mc_6.py.

The wrapper uses a uniform center in the circumscribed square. A, B and
C are full diameters, with B along the first body axis. Distances are in nm.
"""

import numpy as np


def _rand_rotation_matrix(rng):
    """Uniform random rotation via unit quaternion (Shoemake)"""
    u1, u2, u3 = rng.random(3)
    qx = (1.0 - u1) ** 0.5 * np.sin(2.0 * np.pi * u2)
    qy = (1.0 - u1) ** 0.5 * np.cos(2.0 * np.pi * u2)
    qz = (u1) ** 0.5 * np.sin(2.0 * np.pi * u3)
    qw = (u1) ** 0.5 * np.cos(2.0 * np.pi * u3)
    x, y, z, w = qx, qy, qz, qw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _project_ellipsoid_xy(px, py, pz, R):
    inv2 = np.diag([1.0 / px**2, 1.0 / py**2, 1.0 / pz**2])
    M = R @ inv2 @ R.T
    A2 = M[:2, :2]
    b2 = M[:2, 2:3]
    d = float(M[2, 2])
    P = A2 - (b2 @ b2.T) / d
    P = 0.5 * (P + P.T)
    vals, vecs = np.linalg.eigh(P)
    vals = np.clip(vals, 1e-18, None)
    s_major = 1.0 / np.sqrt(vals[0])
    s_minor = 1.0 / np.sqrt(vals[1])
    v = vecs[:, 0]
    psi = float(np.arctan2(v[1], v[0]))
    A_proj = 2.0 * s_minor
    B_proj = 2.0 * s_major
    return float(A_proj), float(B_proj), psi


def sample_projected_probe(A_diam, B_diam, C_diam, rng):
    px = 0.5 * B_diam
    py = 0.5 * A_diam
    pz = 0.5 * C_diam
    R = _rand_rotation_matrix(rng)
    return _project_ellipsoid_xy(px, py, pz, R)


def sample_pore(mu: float, sigma: float, size: int = 1, rng: np.random.Generator | None = None):
    if rng is None:
        rng = np.random.default_rng()
    v1 = rng.lognormal(mean=mu, sigma=sigma, size=size)
    v2 = rng.lognormal(mean=mu, sigma=sigma, size=size)
    a = np.maximum(v1, v2)
    b = np.minimum(v1, v2)
    return a, b


def ellipse_boundary_points(
    semimajor: float, semiminor: float, theta: float, n: int, center: tuple[float, float]
):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    u = semimajor * np.cos(t)
    v = semiminor * np.sin(t)
    c, s = np.cos(theta), np.sin(theta)
    x = c * u - s * v + center[0]
    y = s * u + c * v + center[1]
    return np.stack([x, y], axis=1)


def inside_pore(points: np.ndarray, a: float, b: float) -> bool:
    vals = (points[:, 0] / a) ** 2 + (points[:, 1] / b) ** 2
    return np.all(vals <= 1.0 + 1e-12)


def insertion_trial(
    A: float,
    B: float,
    C: float,
    mu: float,
    sigma: float,
    boundary_pts: int,
    rng: np.random.Generator,
    com_mode: str = "square",
):
    a, b = sample_pore(mu, sigma, size=1, rng=rng)
    a, b = float(a[0]), float(b[0])
    L = max(a, b)
    if com_mode == "square":
        x = rng.uniform(-L, L)
        y = rng.uniform(-L, L)
    elif com_mode == "ellipse":
        r = np.sqrt(rng.random())
        phi = rng.uniform(0.0, 2.0 * np.pi)
        x = a * r * np.cos(phi)
        y = b * r * np.sin(phi)
    else:
        raise ValueError("com_mode must be 'square' or 'ellipse'")

    # Projected diameters are retained for the ensemble plot.
    A_proj, B_proj, psi = sample_projected_probe(A, B, C, rng)
    pts = ellipse_boundary_points(B_proj / 2.0, A_proj / 2.0, psi, boundary_pts, (x, y))
    success = inside_pore(pts, a, b)
    return success, a, b, x, y, psi, A_proj, B_proj


def insertion_proportion(
    A: float,
    B: float,
    C: float,
    mu: float,
    sigma: float,
    n_trials: int,
    boundary_pts: int,
    rng: np.random.Generator | None = None,
    com_mode: str = "square",
):
    if rng is None:
        rng = np.random.default_rng()
    succ = 0
    for _ in range(n_trials):
        ok, *_ = insertion_trial(A, B, C, mu, sigma, boundary_pts, rng, com_mode=com_mode)
        succ += int(ok)
    return succ / n_trials


def _worker_insertion_proportion(args_tuple):
    A, B, C, mu, sigma, n_trials, boundary_pts, seed, com_mode = args_tuple
    rng = np.random.default_rng(seed)
    return insertion_proportion(
        A, B, C, mu, sigma, n_trials, boundary_pts, rng=rng, com_mode=com_mode
    )


def mu_scan_loglink_parallel(
    mu_ln_vals,
    alpha: float,
    A: float,
    B: float,
    C: float,
    n_trials_per_mu: int,
    boundary_pts: int,
    seed: int | None,
    jobs: int,
    com_mode: str = "square",
):
    seeder = np.random.default_rng(seed)
    tasks = []
    for mu_ln in mu_ln_vals:
        sigma_ln = float(np.sqrt(max(0.0, alpha * float(mu_ln))))
        s = int(seeder.integers(0, 2**31 - 1))
        tasks.append(
            (
                float(A),
                float(B),
                float(C),
                float(mu_ln),
                sigma_ln,
                int(n_trials_per_mu),
                int(boundary_pts),
                s,
                com_mode,
            )
        )
    if jobs == 1:
        results = [_worker_insertion_proportion(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=None if jobs <= 0 else jobs) as ex:
            results = list(ex.map(_worker_insertion_proportion, tasks))
    return np.array(results, dtype=float)
