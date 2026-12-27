#!/usr/bin/env python3
"""Debug the flat-arc balance mismatch on frame 0 of clouds_900."""
import time
import numpy as np

import biarc_core
import biarc_harness as H

core, planner_mod, mount, params = H.load_variant("biarc_dbg")
ctrl = H.make_controller(core, mount, params)
k1s, k2s = biarc_core.biarc_grids(params.plan_k_max, params.plan_k_step)
i0 = int(np.argmin(np.abs(k1s)))

frames = H.load_capture(H.DIAG / "clouds_900.npz")[0]
fr = frames[0]
ctrl.process(fr["xyz"], float(fr["t"]), pose=np.zeros(3), path_distance=0.0)

# recompute obstacles exactly as perception did in that call: run the
# planner seam directly on the frame's obstacle set is not exposed, so
# capture via the scorer seam
captured = []
orig = planner_mod.plan_corridor_arcs

def wrapper(obstacles, p):
    captured.append(obstacles)
    return orig(obstacles, p)

planner_mod.plan_corridor_arcs = wrapper
ctrl2 = H.make_controller(core, mount, params)
ctrl2.process(fr["xyz"], float(fr["t"]), pose=np.zeros(3), path_distance=0.0)
obs = captured[-1]
print("n_obs =", obs.shape[0])

curv, free, scores = orig(obs, params)
# baseline balance reconstructed from the source (same code, 29 wide)
p = params
cell = p.plan_cell_m
x_min = -1.0
y_lim = 8.0
import math
x_max = p.plan_range_m + 1.0
nx = int(math.ceil((x_max - x_min) / cell)) + 1
ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
occ = np.zeros((nx, ny), dtype=bool)
ox, oy = obs[:, 0], obs[:, 1]
ix = np.floor((ox - x_min) / cell).astype(np.int64)
iy = np.floor((oy + y_lim) / cell).astype(np.int64)
ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
occ[ix[ok], iy[ok]] = True
radius = p.path_half_width + p.plan_margin_m
rc = int(math.ceil(radius / cell))
limit = (radius / cell) ** 2 + 1e-9
inflated = np.zeros_like(occ)
for dx in range(-rc, rc + 1):
    for dy in range(-rc, rc + 1):
        if dx * dx + dy * dy > limit:
            continue
        xs0, xs1 = max(0, -dx), min(nx, nx - dx)
        ys0, ys1 = max(0, -dy), min(ny, ny - dy)
        if xs0 < xs1 and ys0 < ys1:
            inflated[xs0 + dx:xs1 + dx, ys0 + dy:ys1 + dy] |= occ[xs0:xs1, ys0:ys1]
steps = np.arange(p.plan_first_m, p.plan_range_m + 1e-9, p.plan_step_m)
kk = curv[:, None]
angle = kk * steps[None, :]
flat = np.abs(kk) < 1e-6
safe_k = np.where(flat, 1.0, kk)
xs = np.where(flat, steps[None, :], np.sin(angle) / safe_k)
ys = np.where(flat, 0.0, (1.0 - np.cos(angle)) / safe_k)

bal_base = np.zeros(29)
check_fracs = (0.3, 0.5, 0.7)
search_cells = int(round(3.5 / cell))
for frac in check_fracs:
    j = int(round((frac * p.plan_range_m - p.plan_first_m) / p.plan_step_m))
    j = min(max(j, 0), len(steps) - 1)
    cx, cy = xs[:, j], ys[:, j]
    theta = kk[:, 0] * steps[j]
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    dl_cells = np.full(29, search_cells + 1, dtype=np.int64)
    dr_cells = np.full(29, search_cells + 1, dtype=np.int64)
    for t in range(1, search_cells + 1):
        off = t * cell
        lx, ly = cx - off * sin_t, cy + off * cos_t
        gx_l = np.floor((lx - x_min) / cell).astype(np.int64)
        gy_l = np.floor((ly + y_lim) / cell).astype(np.int64)
        in_l = (gx_l >= 0) & (gx_l < nx) & (gy_l >= 0) & (gy_l < ny)
        hl = inflated[np.clip(gx_l, 0, nx - 1), np.clip(gy_l, 0, ny - 1)] & in_l
        dl_cells = np.where(hl & (dl_cells > search_cells), t, dl_cells)
        rx, ry = cx + off * sin_t, cy - off * cos_t
        gx_r = np.floor((rx - x_min) / cell).astype(np.int64)
        gy_r = np.floor((ry + y_lim) / cell).astype(np.int64)
        in_r = (gx_r >= 0) & (gx_r < nx) & (gy_r >= 0) & (gy_r < ny)
        hr = inflated[np.clip(gx_r, 0, nx - 1), np.clip(gy_r, 0, ny - 1)] & in_r
        dr_cells = np.where(hr & (dr_cells > search_cells), t, dr_cells)
    dl = np.where(dl_cells > search_cells, search_cells * cell, dl_cells * cell)
    dr = np.where(dr_cells > search_cells, search_cells * cell, dr_cells * cell)
    both = (dl_cells <= search_cells) & (dr_cells <= search_cells)
    st = np.minimum(dl, dr) - 0.5 * np.abs(dl - dr)
    print("frac %.1f j=%d s=%.2f  base dl[%d]=%s dr=%s" % (
        frac, j, steps[j], i0, dl[i0], dr[i0]))
    bal_base += np.where(both, st, 0.0)
bal_base /= 3

free2d, scores2d, bal2d = biarc_core.plan_biarcs(obs, params, k1s, k2s)
j0 = int(np.argmin(np.abs(k2s)))
bal_recon = (scores[i0] - free[i0]
              + p.plan_curvature_penalty * abs(curv[i0])) \
    / p.plan_balance_weight
print("baseline  free[%d]=%.17g score=%.17g bal_recon=%.17g bal_mine=%.17g" % (
    i0, free[i0], scores[i0], bal_recon, bal_base[i0]))
print("recon vs mine diff = %.17g" % (bal_recon - bal_base[i0]))
print("biarc     free[%d,%d]=%.17g score=%.17g bal=%.17g" % (
    i0, j0, free2d[i0, j0], scores2d[i0, j0], bal2d[i0, j0]))
print("k1s[i0] = %.17g  k2s[j0] = %.17g" % (k1s[i0], k2s[j0]))
print("score diff = %.17g  bal diff = %.17g" % (
    scores2d[i0, j0] - scores[i0], bal2d[i0, j0] - bal_base[i0]))
