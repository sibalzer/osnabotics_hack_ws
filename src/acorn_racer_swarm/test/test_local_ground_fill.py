#!/usr/bin/env python3
"""Bit-equality proof for the Jacobi fill rewrite (plan section 8.9 /
COMMIT-9) ported into ``scripts/perception.py:estimate_local_ground``.

The ported fill loop (reused ``nb``/``avg`` buffers, edge copies, in-place
``filled[mask] = avg[mask]``, ``x*0.25``) must be BIT-EXACT against the
pre-port reference formula (``np.pad`` per iteration,
``(right + left + down + up) / 4.0``, ``np.where(support, gmin, avg)``)
for every input: deterministic random clouds over flat / sloped / rolling
terrain with missing cells (sparse support), the 90-cell grid cap, and
real capture frames (the four 2564-frame characterization captures).

The reference implementation below is the pre-port function VERBATIM from
the v0.5 base (git 1998537, ``scripts/perception.py``): only the fill loop
differs; everything else (windowing, per-cell minima/anchors, median 3x3,
finite-cell repair, anchors, central-difference gradients) is identical,
so the whole returned dict can be compared bit-for-bit.

Run:  python3 test/test_local_ground_fill.py
Heavy (all 2564 capture frames): ACORN_FILL_CAPTURES=all
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

# The gradient stage can legally produce NaN (inf - inf on cells the fill
# never reached); both implementations do so at exactly the same cells,
# so keep the test output clean of that expected warning.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="invalid value encountered in .+")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import perception  # noqa: E402


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_CHAR_DIR = REPO / "test" / "characterization"
_V2 = _load_char("acorn_fill_v2", _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER


# ---------------------------------------------------------------------------
# The pre-port reference (git 1998537 perception.py, verbatim): np.pad
# Jacobi fill.  Everything except the fill loop is identical to the live
# perception.estimate_local_ground.
# ---------------------------------------------------------------------------

def _estimate_local_ground_reference(
    points: np.ndarray,
    max_range: float = 12.0,
    cell_size: float = 0.5,
    z_min: float = -12.0,
    min_support_cells: int = 16,
    support_points: int = 2,
    n_fill: int = 128,
) -> dict | None:
    if points.size == 0:
        return None
    finite = np.isfinite(points).all(axis=1)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    d = np.hypot(x, y)
    m = finite & (d >= 0.05) & (d <= max_range) & (z >= z_min)
    x, y, z = x[m], y[m], z[m]
    if x.size < min_support_cells:
        return None
    x0 = float(np.floor(x.min() / cell_size) * cell_size)
    y0 = float(np.floor(y.min() / cell_size) * cell_size)
    nx = min(int(np.ceil((x.max() - x0) / cell_size)) + 1, 90)
    ny = min(int(np.ceil((y.max() - y0) / cell_size)) + 1, 90)
    ix = np.clip(((x - x0) / cell_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(((y - y0) / cell_size).astype(np.int64), 0, ny - 1)
    order = np.lexsort((z, iy * nx + ix))
    keys = (iy[order] * nx + ix[order]).astype(np.int64)
    uniq_cells, first = np.unique(keys, return_index=True)
    r = (uniq_cells // nx).astype(np.int64)
    c = (uniq_cells % nx).astype(np.int64)
    minidx = order[first]
    gmin = np.full((ny, nx), np.inf)
    gmin[r, c] = z[minidx]
    mx = np.zeros((ny, nx))
    my = np.zeros((ny, nx))
    mx[r, c] = x[minidx]
    my[r, c] = y[minidx]
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    support = cnt >= support_points
    n_support = int(support.sum())
    if n_support < min_support_cells:
        return None
    # Jacobi fill: unsupported cells take the average of their supported
    # neighbours, iterated until the fill has propagated across the window.
    filled = gmin.copy()
    for _ in range(n_fill):
        nb = np.pad(filled, 1, mode="edge")
        avg = (nb[1:-1, 2:] + nb[1:-1, :-2] + nb[2:, 1:-1] + nb[:-2, 1:-1]) / 4.0
        filled = np.where(support, gmin, avg)
    # Median 3x3 smoothing suppresses single-cell dips and spikes.
    w = np.lib.stride_tricks.sliding_window_view(
        np.pad(filled, 1, mode="edge"), (3, 3))
    filled = np.median(w, axis=(-2, -1))
    finite_cells = np.isfinite(filled)
    if finite_cells.any() and not finite_cells.all():
        filled = np.where(finite_cells, filled, filled[finite_cells].min())
    # Unsupported cells anchor at their centre.
    cx_c = x0 + (np.arange(nx) + 0.5) * cell_size
    cy_c = y0 + (np.arange(ny) + 0.5) * cell_size
    mx = np.where(support, mx, cx_c[None, :])
    my = np.where(support, my, cy_c[:, None])
    # Gradients (central differences, one-sided at borders).
    gx = np.zeros_like(filled)
    gy = np.zeros_like(filled)
    if nx > 2:
        gx[:, 1:-1] = (filled[:, 2:] - filled[:, :-2]) / (2.0 * cell_size)
    if nx > 1:
        gx[:, 0] = (filled[:, 1] - filled[:, 0]) / cell_size
        gx[:, -1] = (filled[:, -1] - filled[:, -2]) / cell_size
    if ny > 2:
        gy[1:-1, :] = (filled[2:, :] - filled[:-2, :]) / (2.0 * cell_size)
    if ny > 1:
        gy[0, :] = (filled[1, :] - filled[0, :]) / cell_size
        gy[-1, :] = (filled[-1, :] - filled[-2, :]) / cell_size
    return dict(x0=x0, y0=y0, nx=nx, ny=ny, cell=cell_size, g=filled,
                gmin=gmin, cnt=cnt, mx=mx, my=my, gx=gx, gy=gy,
                min_pts=support_points, n_support=n_support)


def _bit_equal(a: dict, b: dict | None) -> bool:
    """True when both dicts are the same object-value (None == None).

    NaN == NaN counts as equal (equal_nan): the pre-port formula can
    produce NaN gradients (inf - inf in the one-sided central
    difference) exactly where the rewrite does -- same positions, same
    values, so the equality must be the bit-equality the IEEE-754
    comparison would report with equal_nan.
    """
    if a is None:
        return b is None
    if b is None or set(a) != set(b):
        return False
    for key, val in a.items():
        other = b[key]
        if isinstance(val, np.ndarray):
            if not (val.shape == other.shape and val.dtype == other.dtype
                    and np.array_equal(val, other, equal_nan=True)):
                return False
        elif type(val) is not type(other) or val != other:
            return False
    return True


def _terrain_cloud(rng: np.random.Generator, n: int, kind: str) -> np.ndarray:
    """A robot-frame point cloud over the given terrain profile."""
    x = rng.uniform(0.3, 11.9, n)
    y = rng.uniform(-6.5, 6.5, n)
    if kind == "flat":
        z = rng.normal(0.0, 0.005, n)
    elif kind == "slope":
        z = 0.05 * x - 0.03 * y + rng.normal(0.0, 0.01, n)
    else:  # rolling: mound + dip + roughness
        z = (0.8 * np.exp(-((x - 4.0) ** 2 + (y + 2.0) ** 2) / 4.0)
             - 0.5 * np.exp(-((x - 7.0) ** 2 + (y - 3.0) ** 2) / 3.0)
             + rng.normal(0.0, 0.05, n))
    # Sparsify: drop ~35% of the returns so many cells lack support.
    keep = rng.uniform(0.0, 1.0, n) > 0.35
    pts = np.column_stack((x[keep], y[keep], z[keep]))
    # A few NaN rows must survive the finite filter unchanged.
    pts = np.vstack((pts, np.array([[3.0, 1.0, np.nan]], dtype=np.float64)))
    return pts


class FillBitEqualityTests(unittest.TestCase):
    """Old-vs-new fill on the same clouds: the full dict must be
    bit-identical (the reference formula is the pre-port code)."""

    PARAMS = dict(max_range=12.0, cell_size=0.5, z_min=-12.0,
                  min_support_cells=16, support_points=2)
    # Same defaults minus max_range (the cap test overrides it).
    PARAMS_CAP = dict(cell_size=0.5, z_min=-12.0, min_support_cells=16,
                      support_points=2)

    def test_random_clouds_all_n_fill(self):
        n_fill_values = (1, 3, 16, 128)
        kinds = ("flat", "slope", "rolling")
        for seed in (0, 1, 2, 3, 4, 5):
            rng = np.random.default_rng(seed)
            for kind in kinds:
                pts = _terrain_cloud(rng, 2400, kind)
                for n_fill in n_fill_values:
                    new = perception.estimate_local_ground(
                        pts, n_fill=n_fill, **self.PARAMS)
                    old = _estimate_local_ground_reference(
                        pts, n_fill=n_fill, **self.PARAMS)
                    self.assertTrue(
                        _bit_equal(new, old),
                        "seed=%d kind=%s n_fill=%d" % (seed, kind, n_fill))
                    self.assertIsNotNone(new,
                                         "seed=%d kind=%s" % (seed, kind))

    def test_grid_cap_90(self):
        rng = np.random.default_rng(99)
        # A 46 m window exceeds the 90-cell cap on both axes (nx == ny
        # == 90): the clipping path ix/iy must stay pinned at the caps
        # identically in both implementations.
        x = rng.uniform(0.3, 46.0, 3000)
        y = rng.uniform(-23.0, 23.0, 3000)
        z = 0.04 * x + rng.normal(0.0, 0.02, 3000)
        pts = np.column_stack((x, y, z))
        for n_fill in (1, 128):
            new = perception.estimate_local_ground(
                pts, max_range=46.0, n_fill=n_fill, **self.PARAMS_CAP)
            old = _estimate_local_ground_reference(
                pts, max_range=46.0, n_fill=n_fill, **self.PARAMS_CAP)
            self.assertTrue(_bit_equal(new, old), "n_fill=%d" % n_fill)
            self.assertEqual((new["nx"], new["ny"]), (90, 90))

    def test_sparse_support_none_path(self):
        rng = np.random.default_rng(7)
        # Only a handful of cells hold >= 2 returns: below
        # min_support_cells both implementations must return None.
        pts = np.column_stack((
            rng.uniform(0.5, 11.0, 12),
            rng.uniform(-6.0, 6.0, 12),
            rng.normal(0.0, 0.01, 12)))
        new = perception.estimate_local_ground(pts, **self.PARAMS)
        old = _estimate_local_ground_reference(pts, **self.PARAMS)
        self.assertIsNone(new)
        self.assertTrue(_bit_equal(new, old))


class FillBitEqualityCaptureFramesTests(unittest.TestCase):
    """Same proof over REAL capture frames (the four characterization
    captures, robot-frame clouds as the controller sees them)."""

    N_FRAMES = int(os.environ.get("ACORN_FILL_CAPTURES", "32"))

    @classmethod
    def setUpClass(cls):
        cls.mount, cls.params = _V2._extract_live_config(core)
        cls.cdir = _V2._V1.find_captures_dir()

    def test_capture_frames(self):
        n_checked = 0
        for name in _CAPTURE_ORDER:
            frames = _CAPTURE_LOADER.load_capture(self.cdir / name)
            take = frames if self.N_FRAMES == 0 \
                else frames[:self.N_FRAMES]
            for fr in take:
                robot_pts = core.transform_lidar_points(
                    fr["xyz"], self.mount)
                p = self.params
                new = perception.estimate_local_ground(
                    robot_pts,
                    max_range=p.local_ground_range,
                    cell_size=p.local_ground_cell,
                    z_min=p.local_ground_z_min,
                    min_support_cells=p.local_ground_min_support_cells,
                    support_points=p.local_ground_support_points,
                    n_fill=p.local_ground_fill_iters)
                old = _estimate_local_ground_reference(
                    robot_pts,
                    max_range=p.local_ground_range,
                    cell_size=p.local_ground_cell,
                    z_min=p.local_ground_z_min,
                    min_support_cells=p.local_ground_min_support_cells,
                    support_points=p.local_ground_support_points,
                    n_fill=p.local_ground_fill_iters)
                self.assertTrue(
                    _bit_equal(new, old),
                    "capture=%s t=%r" % (name, fr["t"]))
                n_checked += 1
        self.assertGreater(n_checked, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
