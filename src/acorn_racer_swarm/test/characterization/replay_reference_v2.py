#!/usr/bin/env python3
"""v2 characterization reference: per-frame last_debug + regime pairs (offline).

Extends the v1 command baseline (``replay_reference.py``, schema 1) to pin
EVERY frame of the four recorded captures bit-exactly:

* the issued drive command ``(linear.x, angular.z)`` (float.hex bits),
* the FULL ``last_debug`` dict the controller left behind: every key, its
  exact value with its exact Python type (int / float bits / str / None),
  and the dict's KEY ORDER (recorded as a [key, encoding] pair list),
* whether the frame was a no-cloud (fallback) frame (``last_debug`` was
  NOT rebound; ``regime`` is null),
* the behaviour regime pair ``(entry, issuing)`` derived by a straight
  mirror of the pinned 6ac3f0a control flow (see COVERAGE.md).  After the
  Part-B refactor the same pair is read from the controller's
  ``last_behavior_path`` hook instead, so the pinned reference doubles as
  the refactor proof.

Usage (plain python3 + numpy, no ROS, no Gazebo):

    # check (default): replays the pinned 6ac3f0a core and demands
    # bit-exact equality with the committed reference:
    python3 test/characterization/replay_reference_v2.py

    # check the LIVE worktree core instead (Part-B refactor validation;
    # requires the last_behavior_path hook to exist):
    python3 test/characterization/replay_reference_v2.py --live

    # regenerate the reference (explicit only; double replay self-check):
    python3 test/characterization/replay_reference_v2.py --write-reference

Determinism, capture discovery, node-config extraction and the pinned
harness are shared with the v1 tool (imported, not duplicated): the
controller under test is the 6ac3f0a code materialised by make_harness.py
via ``git show`` -- never silently regenerated.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import math
import os
import sys
import time
import types
import unittest
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _import_v1():
    """Load the committed v1 tool under a v2-private module name.

    The v1 module keeps the SHARED harness pieces (capture discovery +
    SHA-256, pinned-harness materialiser/loader, node-config AST extractor,
    per-capture stats blocks, the v1 replay itself) in one place; this tool
    reuses them instead of duplicating them.  It is imported under the name
    ``acorn_char_v2_v1`` so the two tools can coexist in one process
    (v1 itself pins its harness modules as ``acorn_char_make_harness`` /
    the synthetic ``acorn_char_pinned_pkg`` package [core + behavior] /
    ``acorn_char_replay_capture`` -- the same pinned code, so the cache is
    deliberately shared).
    """
    name = "acorn_char_v2_v1"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / "replay_reference.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_V1 = _import_v1()

import numpy as np  # noqa: E402  (v1 set the single-thread env before its own numpy)

CAPTURE_ORDER = _V1.CAPTURE_ORDER          # 4 captures, replayed in this order
REFERENCE = _HERE / "replay_reference_v2.json"
_SCHEMA = 2
_PKG = _HERE.parents[1]                    # acorn_racer_swarm/ (live core for --live)

#: The controller state the mirror models per frame (pre/post snapshot).
#: The sheep-internal state is deliberately NOT in the list: it lives in
#: ``_update_sheep_wait`` (core in both parts); the mirror consumes its
#: OUTCOME (the recorded ``shw``) and models only the two recovery-relevant
#: side effects the wait branch has (``_zero_since = None``, ``_rb_streak = 0``).
_SNAP_ATTRS = (
    "last_command", "last_update_time",
    "ground_coeff", "good_ground_streak", "local_ground_cells",
    "prev_heading", "prev_kappa", "filtered_omega", "_omega_initialized",
    "_zero_since", "_recovery_until", "_recovery_hold_until",
    "_recovery_hold_done", "_recovery_cooldown_until", "_recovery_count",
    "_rb_streak", "_escape_until", "_escape_omega", "_escape_count",
    "_pos_hist", "_yaw_hist",
)


def _snap_get(ctrl, name):
    if name == "ground_coeff":
        gc = getattr(ctrl, "ground_coeff")
        return None if gc is None else tuple(float(c) for c in gc)
    if name in ("_pos_hist", "_yaw_hist"):
        # VALUE copy: process() appends to the controller's own list in
        # place, so a live reference would already be mutated by the time
        # the pre snapshot is consumed.
        return list(getattr(ctrl, name))
    return getattr(ctrl, name)


def _snapshot(ctrl) -> dict:
    """One consistent pre- or post-process() snapshot of the mirror state."""
    snap = {name: _snap_get(ctrl, name) for name in _SNAP_ATTRS}
    snap["luid"] = id(ctrl.last_debug)
    snap["ldbg"] = dict(ctrl.last_debug)     # content copy for no-cloud detection
    return snap


def _bits_equal(x, y) -> bool:
    """Equality with float.bit semantics for scalar floats (NaN-safe)."""
    if isinstance(x, float) and isinstance(y, float):
        return math.isnan(x) and math.isnan(y) or x.hex() == y.hex()
    return x == y


def _snap_equal(a: dict, b: dict, say) -> bool:
    """Assert the mirror-predicted post snapshot equals the real one."""
    ok = True
    for name in _SNAP_ATTRS:
        va, vb = a[name], b[name]
        if not _bits_equal(va, vb):
            say("  MIRROR-STATE: %s %r != %r" % (name, va, vb)); ok = False
    return ok


# ---------------------------------------------------------------------------
# Value encoding: exact Python type + float bits for last_debug values
# ---------------------------------------------------------------------------

def encode_value(x) -> list:
    """Encode one last_debug value as [tag, payload], type-preserving.

    ``i`` int, ``f`` float (hex bits), ``s`` str, ``n`` None, ``b`` bool.
    Any other type (e.g. a numpy scalar leaking in) is a hard error -- the
    reference must name every type that ever appears.
    """
    if isinstance(x, bool):
        return ["b", x]
    if isinstance(x, int):
        return ["i", x]
    if isinstance(x, float):
        return ["f", x.hex()]
    if isinstance(x, str):
        return ["s", x]
    if x is None:
        return ["n"]
    raise TypeError("unsupported last_debug value type: %r (%r)"
                      % (x, type(x)))


def encode_debug(d: dict) -> list:
    """The full dict as an ordered [key, encoding] pair list."""
    return [[k, encode_value(v)] for k, v in d.items()]


def encode_hook(pair) -> list:
    """The last_behavior_path hook value: (entry, issuing) or None."""
    if pair is None:
        return ["n"]
    entry, issuing = pair
    if not (isinstance(entry, str) and isinstance(issuing, str)):
        raise TypeError("malformed behaviour hook: %r" % (pair,))
    return ["p", entry, issuing]


def decode_hook(rec) -> tuple:
    if rec == ["n"]:
        return None
    return (rec[1], rec[2])


# ---------------------------------------------------------------------------
# Perception mirror (pure re-derivation from the cloud; no controller state
# except the carried ground plane, which the real code keeps across frames)
# ---------------------------------------------------------------------------

def _ground_streak_mirrored(pre_gc, pre_gcs, coeff):
    """Mirror of the process() plane bookkeeping (core lines ~866-873)."""
    if coeff is not None:
        return True, min(pre_gcs + 1, 10)
    if pre_gc is not None and pre_gcs >= 2:
        return True, pre_gcs          # stale plane kept, streak unchanged
    return False, pre_gcs


def _perception_mirror(core, ctrl, sensor_pts, pre):
    """Recompute what process() computed this frame, from the cloud only.

    Returns a dict with: robot_pts, fresh_coeff, carried_gc (the stored
    ground_coeff after this frame -- fresh fit or the stale one kept
    through occlusion; what extract_obstacles() and the sheep wait see),
    gnd, ground_heights, lgs, obstacles.  All perception functions are pure
    (no controller state), so this is a straight re-derivation; the only
    stateful piece is the carried plane, mirrored from the pre snapshot
    with the exact streak rule.
    """
    p = ctrl.params
    robot_pts = core.transform_lidar_points(sensor_pts, ctrl.mount)
    coeff = core.estimate_ground_plane(
        robot_pts, ground_range=p.ground_range, cell_size=p.ground_cell_size)
    gc_present, gcs = _ground_streak_mirrored(pre["ground_coeff"],
                                              pre["good_ground_streak"], coeff)
    carried_gc = coeff if coeff is not None else pre["ground_coeff"]
    ground_heights = None
    gnd = None
    if p.local_ground_enable:
        if coeff is None:
            use_local = True
        else:
            misfit = core.plane_terrain_misfit(
                robot_pts, coeff,
                ground_range=p.ground_range, cell_size=p.ground_cell_size)
            use_local = (misfit is None
                          or misfit > p.local_ground_planar_tol)
        if use_local:
            gnd = core.estimate_local_ground(
                robot_pts,
                max_range=p.local_ground_range,
                cell_size=p.local_ground_cell,
                z_min=p.local_ground_z_min,
                min_support_cells=p.local_ground_min_support_cells,
                support_points=p.local_ground_support_points,
                n_fill=p.local_ground_fill_iters,
            )
            if gnd is not None:
                ground_heights = core.local_ground_heights(
                    robot_pts, gnd, p.local_ground_surface_band)
    lgs = int(gnd["n_support"]) if gnd is not None else 0
    obstacles = core.extract_obstacles(
        robot_pts,
        carried_gc,
        max_range=p.max_range,
        min_height=p.min_height,
        max_height=p.max_height,
        ground_heights=ground_heights,
    )
    return dict(robot_pts=robot_pts, coeff=coeff, gc_present=gc_present,
                gcs=gcs, carried_gc=carried_gc, gnd=gnd,
                ground_heights=ground_heights, lgs=lgs, obstacles=obstacles)


# ---------------------------------------------------------------------------
# Recovery mirrors (straight-line copies of the pinned core.py methods)
# ---------------------------------------------------------------------------

def _scratch_planner(core, ctrl, prev_kappa, obstacles, now):
    """Run the planner on a throwaway controller.

    ``_command_from_obstacles`` only READS ``self.params`` and
    ``self.prev_kappa`` (the debug dict uses ground_coeff/streak too, but
    they never influence the command), so a fresh scratch controller with
    the frame's pre prev_kappa reproduces the planner's raw (v, w) without
    touching the real controller's state.  The scratch's own state writes
    are discarded.
    """
    scr = core.ControllerCore(ctrl.mount, ctrl.params)
    scr.prev_kappa = prev_kappa
    cmd = scr._command_from_obstacles(obstacles, now)
    return (float(cmd[0]), float(cmd[1])), scr


def _rear_clearance_mirrored(obstacles, p) -> float:
    """Mirror of ControllerCore._rear_clearance (core lines ~704-718)."""
    if not p.recovery_rear_check or obstacles.size == 0:
        return float("inf")
    if obstacles.ndim != 2 or obstacles.shape[1] < 2:
        return float("inf")
    x = obstacles[:, 0]
    y = obstacles[:, 1]
    limit = (p.recovery_reverse_speed * p.recovery_reverse_time
             + p.recovery_rear_extent_m + p.recovery_rear_margin_m)
    mask = ((x >= -limit) & (x <= -0.08)
            & (np.abs(y) <= p.recovery_rear_half_width_m))
    if not np.any(mask):
        return float("inf")
    return float(np.min(-x[mask]))


def _budget_mirrored(obstacles, p) -> float:
    """Mirror of ControllerCore._reverse_budget (core lines ~720-731)."""
    if not p.recovery_rear_check:
        return p.recovery_reverse_time
    clearance = _rear_clearance_mirrored(obstacles, p)
    if not math.isfinite(clearance):
        return p.recovery_reverse_time
    allowed = (clearance - p.recovery_rear_extent_m
               - p.recovery_rear_margin_m)
    if allowed < p.recovery_rear_min_move_m:
        return 0.0
    return min(p.recovery_reverse_time,
               allowed / p.recovery_reverse_speed)


def _orbit_yaw_mirrored(hist, now, p) -> tuple:
    """Mirror of ControllerCore._multi_scale_orbit (core lines ~733-774).

    Runs over a COPY of the yaw history (the caller appends the current
    frame before calling, exactly like process()); returns (triggered,
    history_after_window_pop).
    """
    h = list(hist)
    while h and now - h[0][0] > p.recovery_orbit_yaw_window:
        h.pop(0)
    if len(h) < 3:
        return False, h
    t0, _yaw0, x0, y0 = h[0]
    span = now - t0
    if span < p.recovery_orbit_yaw_window - 0.15:
        return False, h
    incs: list[float] = []
    arc = 0.0
    for i in range(1, len(h)):
        d = h[i][1] - h[i - 1][1]
        incs.append(d - 2.0 * math.pi * math.floor(d / (2.0 * math.pi) + 0.5))
        arc += math.hypot(h[i][2] - h[i - 1][2], h[i][3] - h[i - 1][3])
    dyaw = math.fsum(incs)
    if abs(dyaw) < p.recovery_orbit_yaw_min:
        return False, h
    for d in incs:
        if d * dyaw < -0.02:
            return False, h
    if arc < p.recovery_orbit_yaw_min_speed * span:
        return False, h
    phi = abs(dyaw) / (len(h) - 1)
    radius = arc / abs(dyaw)
    if phi > 1e-6:
        radius /= 2.0 * math.sin(phi / 2.0) / phi
    if not (p.recovery_orbit_yaw_min_radius - 1e-9
            <= radius <= p.recovery_orbit_yaw_max_radius + 1e-9):
        return False, h
    expected_chord = arc * 2.0 * abs(math.sin(dyaw / 2.0)) / abs(dyaw)
    chord = math.hypot(h[-1][2] - x0, h[-1][3] - y0)
    return (abs(chord - expected_chord)
            <= p.recovery_orbit_yaw_chord_tol * arc), h


def _escape_mirrored(core, obstacles, now, p, m) -> bool:
    """Mirror of ControllerCore._maybe_start_escape (core lines ~776-831).

    ``m`` is the mirror state dict; the method's state writes are applied
    to it verbatim.  Returns whether an escape was started.
    """
    m["rb"] += 1
    if not (p.escape_enable and m["rb"] >= p.escape_after_rb):
        return False
    left, right = core.rotational_clearances(obstacles, p)
    if m["ec"] >= p.escape_max_repeats:
        omega = (p.escape_spin_rate
                if (m["ec"] & 1) == 0 else -p.escape_spin_rate)
    else:
        diff = left - right
        if diff > 1e-6:
            omega = p.escape_spin_rate
        elif diff < -1e-6:
            omega = -p.escape_spin_rate
        else:
            omega = (p.escape_spin_rate
                     if (m["ec"] & 1) == 0 else -p.escape_spin_rate)
    m["ec"] += 1
    m["eo"] = float(np.clip(omega, -p.max_turn_rate, p.max_turn_rate))
    m["eu"] = now + p.escape_spin_time
    m["zs"] = None
    m["hu"] = None
    m["hd"] = False
    m["cu"] = m["eu"] + p.recovery_cooldown
    m["phist"] = []
    m["yhist"] = []
    m["ph"] = 0.0
    m["pk"] = 0.0
    m["fw"] = 0.0
    m["oi"] = False
    return True


def _cmd_equal(a: tuple, b: tuple) -> bool:
    return a[0].hex() == b[0].hex() and a[1].hex() == b[1].hex()


_ABSENT = object()


def _mirror_state(pre) -> dict:
    """The mirror's working copy of the frame's PRE state.

    Short keys (m["lcmd"], m["ru"], ...) map one-to-one onto the
    _SNAP_ATTRS names via :func:`_to_snap`; the odometry histories are
    COPIED (the mirror pops/clears them in place).
    """
    return {
        "lcmd": pre["last_command"],
        "gc": pre["ground_coeff"], "gcs": pre["good_ground_streak"],
        "lgs": pre["local_ground_cells"],
        "ph": pre["prev_heading"], "pk": pre["prev_kappa"],
        "fw": pre["filtered_omega"], "oi": pre["_omega_initialized"],
        "zs": pre["_zero_since"], "ru": pre["_recovery_until"],
        "hu": pre["_recovery_hold_until"], "hd": pre["_recovery_hold_done"],
        "cu": pre["_recovery_cooldown_until"],
        "rcount": pre["_recovery_count"],
        "rb": pre["_rb_streak"], "eu": pre["_escape_until"],
        "eo": pre["_escape_omega"], "ec": pre["_escape_count"],
        "phist": list(pre["_pos_hist"]), "yhist": list(pre["_yaw_hist"]),
    }


def _to_snap(m: dict, t: float) -> dict:
    """Mirror state expressed in _SNAP_ATTRS names (the assert shape).

    ``last_update_time`` is the frame's ``now`` (set at the top of
    process(), before any early return).
    """
    return {
        "last_command": m["lcmd"], "last_update_time": t,
        "ground_coeff": m["gc"], "good_ground_streak": m["gcs"],
        "local_ground_cells": m["lgs"],
        "prev_heading": m["ph"], "prev_kappa": m["pk"],
        "filtered_omega": m["fw"], "_omega_initialized": m["oi"],
        "_zero_since": m["zs"], "_recovery_until": m["ru"],
        "_recovery_hold_until": m["hu"], "_recovery_hold_done": m["hd"],
        "_recovery_cooldown_until": m["cu"],
        "_recovery_count": m["rcount"],
        "_rb_streak": m["rb"], "_escape_until": m["eu"],
        "_escape_omega": m["eo"], "_escape_count": m["ec"],
        "_pos_hist": m["phist"], "_yaw_hist": m["yhist"],
    }


# ---------------------------------------------------------------------------
# Per-frame record: replay one frame, mirror the control flow, assert both
# ---------------------------------------------------------------------------

def record_frame(core, ctrl, fr, cap: str, i: int, t: float,
                 pose, path_distance: float, say, want_hook: bool
                 ) -> "tuple[dict, bool, list]":
    """Feed one captured frame to ``ctrl`` and build its v2 record.

    Returns ``(record, ok, problems)``.  The record pins: the issued
    (v, w) bits, the input (t, pd) bits, empty/rebound/no-cloud flags, the
    regime pair derived by the mirror, and the full last_debug dict with
    key order and per-value encoding.

    The mirror is a straight-line copy of the pinned process() lines
    922-1162 (escape / reverse / hold / orbit / stuck blocks) fed by:
    a pre-snapshot of the controller state, the perception mirror (pure
    re-derivation from the cloud), and a scratch planner (throwaway
    controller, copied prev_kappa) for the planner's RAW command -- the
    real process() overwrites last_command on every gating branch, so the
    raw planner output only exists on the scratch.  Every frame the mirror
    must (a) predict the issued command bit-exactly and (b) predict the
    full post snapshot (see _SNAP_ATTRS) -- any deviation is a hard fail.
    """
    problems: list[str] = []
    p = ctrl.params
    pre = _snapshot(ctrl)

    pose_xy = None
    pose_yaw = None
    if pose is not None and len(pose) >= 2:
        pose_xy = (float(pose[0]), float(pose[1]))
        if len(pose) >= 3:
            pose_yaw = float(pose[2])

    empty = 1 if fr["xyz"].size == 0 else 0
    v, w = ctrl.process(fr["xyz"], t, pose=pose, path_distance=path_distance)
    post = _snapshot(ctrl)
    rebound = post["luid"] != pre["luid"]
    no_cloud = (not rebound) and post["ldbg"] == pre["ldbg"]

    hook = _ABSENT
    if want_hook:
        hook = getattr(ctrl, "last_behavior_path", _ABSENT)

    if no_cloud:
        # Fallback frame.  The old _fallback() always leaves (0.0, 0.0)
        # (its stale_timeout if/else is dead code -- both branches assign
        # the same command), and it touches nothing but last_command /
        # last_update_time (the latter set at the top of process()).
        m = _mirror_state(pre)
        m["lcmd"] = (0.0, 0.0)
        issuing, entry = "fallback", None
        if (not _cmd_equal((v, w), (0.0, 0.0))
                or not _snap_equal(_to_snap(m, t), post, say)):
            problems.append("  FRAME %s:%d no-cloud frame did not mirror "
                            "(v,w)=(%s,%s)" % (cap, i, v.hex(), w.hex()))
    else:
        per = _perception_mirror(core, ctrl, fr["xyz"], pre)
        plan, scr = _scratch_planner(core, ctrl, pre["prev_kappa"],
                                     per["obstacles"], t)
        v_plan, w_plan = plan
        if per["obstacles"].size == 0:
            planner_label = "planner_open"
        elif v_plan == 0.0:
            planner_label = "planner_stop"
        else:
            planner_label = "planner_drive"
        shw_post = post["ldbg"]["shw"]

        m = _mirror_state(pre)
        m["gc"] = (None if per["carried_gc"] is None
                  else tuple(float(c) for c in per["carried_gc"]))
        m["gcs"] = per["gcs"]
        m["lgs"] = per["lgs"]
        # Planner side effects on the heading memory (open: pk *= 0.6,
        # stop/drive: pk = kappa; filtered_omega = 0 or omega) -- read
        # from the scratch, which ran the identical code path.
        m["pk"] = scr.prev_kappa
        m["fw"] = scr.filtered_omega
        hold_cancelled = False
        issuing = None
        entry = None
        if shw_post == 1:
            # Sheep wait branch (core lines ~926-936): (0,0), shw=1,
            # rec=0, and the only two recovery-relevant side effects:
            m["zs"] = None
            m["rb"] = 0
            m["lcmd"] = (0.0, 0.0)
            issuing, entry = "sheep_wait", "SHEEP_WAIT"
        elif p.recovery_enable:
            # ---- escape spin block (core lines ~944-978) ----
            if m["eu"] is not None:
                if t < m["eu"]:
                    if v_plan > p.recovery_zero_speed:
                        # Planner found a forward gap: cancel the spin and
                        # hand the planner command back (return, core 960).
                        m["eu"] = None
                        m["eo"] = 0.0
                        m["rb"] = 0
                        m["ec"] = 0
                        m["zs"] = None
                        m["hu"] = None
                        m["hd"] = False
                        m["cu"] = t + p.recovery_cooldown
                        m["lcmd"] = plan
                        issuing, entry = "spin_cancel", "DRIVE"
                    else:
                        m["lcmd"] = (0.0, m["eo"])
                        issuing, entry = "spin_hold", "SPIN"
                else:
                    # Spin window expired: clear + fall through (core 965-978)
                    m["eu"] = None
                    m["eo"] = 0.0
                    m["rb"] = 0
                    m["zs"] = None
                    m["hu"] = None
                    m["hd"] = False
                    m["cu"] = t + p.recovery_cooldown
                    m["phist"] = []
                    m["yhist"] = []
                    m["ph"] = 0.0
                    m["pk"] = 0.0
                    m["fw"] = 0.0
                    m["oi"] = False
            # ---- reverse continuation block (core lines ~979-1013) ----
            if issuing is None and m["ru"] is not None:
                if t < m["ru"]:
                    budget = _budget_mirrored(per["obstacles"], p)
                    if budget <= 0.0:
                        # AB1: abort the running reverse (core 985-997)
                        m["ru"] = None
                        m["zs"] = None
                        m["phist"] = []
                        m["yhist"] = []
                        if _escape_mirrored(core, per["obstacles"], t, p, m):
                            m["lcmd"] = (0.0, m["eo"])
                            issuing, entry = "abort_ab1_spin", "SPIN"
                        else:
                            m["cu"] = t + p.recovery_cooldown
                            m["lcmd"] = (0.0, 0.0)
                            issuing, entry = "abort_ab1", "DRIVE"
                    else:
                        m["ru"] = min(m["ru"], t + budget)
                        m["rb"] = 0
                        m["ec"] = 0
                        m["lcmd"] = (-p.recovery_reverse_speed, 0.0)
                        issuing, entry = "reverse_run", "REVERSE"
                else:
                    # Reverse window expired: clear + fall through
                    # (core 1005-1013)
                    m["ru"] = None
                    m["cu"] = t + p.recovery_cooldown
                    m["zs"] = None
                    m["phist"] = []
                    m["yhist"] = []
                    m["ph"] = 0.0
                    m["pk"] = 0.0
                    m["fw"] = 0.0
                    m["oi"] = False
            # ---- hold block (core lines ~1017-1055) ----
            if issuing is None and m["hu"] is not None:
                if v_plan > p.recovery_zero_speed:
                    # hold_cancel (core 1018-1021): NO return -- the frame
                    # falls through to orbit/stuck/planner below
                    m["hu"] = None
                    m["hd"] = False
                    m["rb"] = 0
                    hold_cancelled = True
                elif t < m["hu"]:
                    m["lcmd"] = (0.0, 0.0)
                    issuing, entry = "hold", "HOLD"
                else:
                    m["hu"] = None
                    m["hd"] = True
                    budget = _budget_mirrored(per["obstacles"], p)
                    if budget <= 0.0:
                        # AB2: hold expired but reverse unsafe (core 1031-1043)
                        m["hd"] = False
                        m["zs"] = None
                        if _escape_mirrored(core, per["obstacles"], t, p, m):
                            m["lcmd"] = (0.0, m["eo"])
                            issuing, entry = "abort_ab2_spin", "SPIN"
                        else:
                            m["cu"] = t + p.recovery_cooldown
                            m["lcmd"] = (0.0, 0.0)
                            issuing, entry = "abort_ab2", "DRIVE"
                    else:
                        m["ru"] = t + budget
                        m["rb"] = 0
                        m["ec"] = 0
                        m["cu"] = m["ru"] + p.recovery_cooldown
                        m["rcount"] += 1
                        m["zs"] = None
                        m["phist"] = []
                        m["yhist"] = []
                        m["lcmd"] = (-p.recovery_reverse_speed, 0.0)
                        issuing, entry = "reverse_start_holdend", "REVERSE"
            # ---- orbit / stuck block (core lines ~1056-1160) ----
            if issuing is None:
                orbit_stuck = False
                if pose_xy is not None:
                    m["phist"].append((t, pose_xy[0], pose_xy[1]))
                    if pose_yaw is not None:
                        m["yhist"].append(
                            (t, pose_yaw, pose_xy[0], pose_xy[1]))
                    while (m["phist"]
                           and t - m["phist"][0][0] > p.recovery_orbit_window):
                        m["phist"].pop(0)
                    if m["phist"]:
                        t0, x0, y0 = m["phist"][0]
                        if (t - t0 >= p.recovery_orbit_window - 0.15
                                and math.hypot(pose_xy[0] - x0,
                                                pose_xy[1] - y0)
                                <= p.recovery_orbit_radius
                                and v_plan > 0.3):
                            orbit_stuck = True
                if (p.recovery_orbit_yaw_enable
                        and pose_xy is not None
                        and v_plan > 0.3
                        and not orbit_stuck):
                    orbit_yaw, m["yhist"] = _orbit_yaw_mirrored(
                        m["yhist"], t, p)
                    if orbit_yaw:
                        orbit_stuck = True
                stuck = False
                if v_plan <= p.recovery_zero_speed:
                    if m["zs"] is None:
                        m["zs"] = t
                    else:
                        limit = (0.35 if m["hd"] else p.recovery_stuck_time)
                        if t - m["zs"] >= limit:
                            stuck = True
                else:
                    m["zs"] = None
                    m["hd"] = False
                    if not orbit_stuck:
                        m["rb"] = 0
                        m["ec"] = 0
                if orbit_stuck and t >= m["cu"]:
                    budget = _budget_mirrored(per["obstacles"], p)
                    if budget <= 0.0:
                        # AB3: orbiting but reverse unsafe (core 1105-1114)
                        if _escape_mirrored(core, per["obstacles"], t, p, m):
                            m["lcmd"] = (0.0, m["eo"])
                            issuing, entry = "abort_ab3_spin", "SPIN"
                        else:
                            m["cu"] = t + p.recovery_cooldown
                            m["lcmd"] = (0.0, 0.0)
                            issuing, entry = "abort_ab3", "DRIVE"
                    else:
                        m["ru"] = t + budget
                        m["rb"] = 0
                        m["ec"] = 0
                        m["cu"] = m["ru"] + p.recovery_cooldown
                        m["rcount"] += 1
                        m["zs"] = None
                        m["phist"] = []
                        m["yhist"] = []
                        m["lcmd"] = (-p.recovery_reverse_speed, 0.0)
                        issuing, entry = "reverse_start_orbit", "REVERSE"
                if (issuing is None and stuck and t >= m["cu"]
                        and not m["hd"]):
                    hold_s = (p.recovery_hold_time_early
                              if path_distance < p.recovery_early_path
                              else p.recovery_hold_time)
                    m["hu"] = t + hold_s
                    m["lcmd"] = (0.0, 0.0)
                    issuing, entry = "hold_start", "HOLD"
                if (issuing is None and stuck and t >= m["cu"]
                        and m["hd"]):
                    budget = _budget_mirrored(per["obstacles"], p)
                    if budget <= 0.0:
                        # AB4: second stuck cycle, reverse unsafe
                        # (core 1138-1148)
                        m["hd"] = False
                        if _escape_mirrored(core, per["obstacles"], t, p, m):
                            m["lcmd"] = (0.0, m["eo"])
                            issuing, entry = "abort_ab4_spin", "SPIN"
                        else:
                            m["cu"] = t + p.recovery_cooldown
                            m["lcmd"] = (0.0, 0.0)
                            issuing, entry = "abort_ab4", "DRIVE"
                    else:
                        m["ru"] = t + budget
                        m["rb"] = 0
                        m["ec"] = 0
                        m["cu"] = m["ru"] + p.recovery_cooldown
                        m["rcount"] += 1
                        m["zs"] = None
                        m["phist"] = []
                        m["yhist"] = []
                        m["lcmd"] = (-p.recovery_reverse_speed, 0.0)
                        issuing, entry = "reverse_start_stuck", "REVERSE"
                if issuing is None:
                    # Final planner return (core line 1162).  A frame that
                    # ran the hold_cancel branch is named for that event;
                    # everything else carries the planner variant label.
                    m["lcmd"] = plan
                    issuing = ("hold_cancel" if hold_cancelled
                               else planner_label)
                    entry = "DRIVE"

        if not _cmd_equal((v, w), m["lcmd"]):
            problems.append(
                "  FRAME %s:%d mirror issued (%s,%s) but the controller "
                "issued (%s,%s) [regime would be %s/%s]"
                % (cap, i, m["lcmd"][0].hex(), m["lcmd"][1].hex(),
                   v.hex(), w.hex(), entry, issuing))
        elif not _snap_equal(_to_snap(m, t), post, say):
            problems.append("  FRAME %s:%d post-state mismatch "
                            "(see MIRROR-STATE lines above)" % (cap, i))

    regime = None if no_cloud else [entry, issuing]
    record = {
        "cap": cap,
        "i": i,
        "t": t.hex(),
        "pd": path_distance.hex(),
        "cmd": [v.hex(), w.hex()],
        "empty": empty,
        "rebound": 1 if rebound else 0,
        "no_cloud": 1 if no_cloud else 0,
        "regime": regime,
        "debug": encode_debug(post["ldbg"]),
    }
    if want_hook:
        if hook is _ABSENT:
            problems.append("  FRAME %s:%d live core has no "
                            "last_behavior_path hook" % (cap, i))
        else:
            record["hook"] = encode_hook(hook)
    ok = not problems
    return record, ok, problems


# ---------------------------------------------------------------------------
# Core selection (pinned harness vs live worktree)
# ---------------------------------------------------------------------------

def _harness_block() -> dict:
    """generated.harness: pinned commit + per-file git blob SHA-1s."""
    manifest = _V1._HARNESS / "manifest.txt"
    commit = None
    files = {}
    for line in manifest.read_text().splitlines():
        if line.startswith("harness commit: "):
            commit = line[len("harness commit: "):].strip()
            continue
        parts = line.split()
        if len(parts) == 3 and parts[1].startswith("blob:"):
            files[parts[2]] = parts[1][len("blob:"):]
    if not commit or not files:
        raise RuntimeError(
            "harness manifest missing or malformed: %s" % manifest)
    return {"commit": commit, "files": files}


def _load_live_core():
    """Import the LIVE package core under a synthetic package name.

    The refactor (Part B) makes core.py do ``from . import behavior``;
    importing it through a real package binding (``__path__`` =
    scripts/) lets that relative import resolve to scripts/behavior.py
    exactly as the install layout does.
    """
    pkg_name = "acorn_char_live_pkg"
    if pkg_name in sys.modules:
        return importlib.import_module(pkg_name + ".core")
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(_PKG / "scripts")]
    sys.modules[pkg_name] = pkg
    return importlib.import_module(pkg_name + ".core")


def _extract_live_config(core) -> tuple:
    """ControllerParams/LidarMount from the LIVE scripts/racer.py."""
    tree = ast.parse((_PKG / "scripts" / "racer.py").read_text())
    mount_kw = params_kw = None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)):
            continue
        tgt = node.targets[0].attr
        kind = node.value.func.attr
        if tgt == "mount" and kind == "LidarMount":
            mount_kw = _V1._declare_defaults(node.value, "LidarMount")
        elif tgt == "params" and kind == "ControllerParams":
            params_kw = _V1._declare_defaults(node.value, "ControllerParams")
    if not mount_kw or not params_kw:
        raise ValueError("could not extract declare_parameter defaults "
                         "from the live scripts/racer.py")
    return core.LidarMount(**mount_kw), core.ControllerParams(**params_kw)


# ---------------------------------------------------------------------------
# The replay (one fresh controller over all four captures, like v1)
# ---------------------------------------------------------------------------

def replay_v2(core, mount, params, cdir, say, want_hook: bool):
    """Replay every frame with per-frame mirror asserts.

    Returns ``(records, per_capture, warn_lines)``; ``records is None``
    signals a hard mirror failure (already reported through ``say``).
    """
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    records: list = []
    per_capture: list[dict] = []
    warn_lines: list[str] = []
    for name in CAPTURE_ORDER:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            frames = _V1._CAPTURE_LOADER.load_capture(cdir / name)
            n = len(frames)
            if n == 0:
                say("FAIL: capture %s contains no frames" % name)
                return None, None, None
            t0 = float(frames[0]["t"])
            for i, fr in enumerate(frames):
                odom = fr["odom"]
                if np.isfinite(odom).all():
                    if last_odom is not None:
                        step = math.hypot(odom[0] - last_odom[0],
                                          odom[1] - last_odom[1])
                        if step < 1.0:
                            path_distance += step   # node's literal rule
                    last_odom = (float(odom[0]), float(odom[1]))
                    pose = odom
                t = float(fr["t"])
                record, ok, problems = record_frame(
                    core, ctrl, fr, name, i, t, pose, path_distance,
                    say, want_hook)
                for line in problems:
                    say(line, flush=True)
                if not ok:
                    return None, None, None
                records.append(record)
            t1 = float(frames[-1]["t"])
        for w in wrec:
            warn_lines.append(
                "%s: %s" % (type(w.message).__name__,
                            str(w.message).splitlines()[0]))
        per_capture.append({
            "name": name, "n_frames": n, "t0": t0, "t1": t1,
            "path_distance_end": path_distance,
        })
        say("  %-18s %4d frames  t=%.3f..%.3f s  path_end=%.2f m"
            % (name, n, t0, t1, path_distance), flush=True)
    return records, per_capture, warn_lines


# ---------------------------------------------------------------------------
# Reference write / check
# ---------------------------------------------------------------------------

def _generated_block() -> dict:
    return {
        "tool": "test/characterization/replay_reference_v2.py",
        "git_head": _V1._git_head(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "thread_env": {k: os.environ[k] for k in _V1._THREAD_ENV},
        "harness": _harness_block(),
    }


def run_write(captures_dir: str | None = None, say=print) -> int:
    """Explicit reference regeneration (--write-reference only).

    Two full replays of the PINNED 6ac3f0a core must be record-identical
    (commands, last_debug, regime pairs, flags) before anything is
    written, so a nondeterministic environment can never poison the
    reference silently.
    """
    try:
        cdir = _V1.find_captures_dir(captures_dir)
    except FileNotFoundError as exc:
        say(str(exc))
        return 1
    mount, params = _V1.extract_node_config(_V1._CORE)
    say("characterization v2 reference: WRITE (pinned 6ac3f0a core)")
    say("  captures dir : %s" % cdir)
    say("  threads      : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _V1._THREAD_ENV))
    t0 = time.perf_counter()
    records_a, per_a, warn_a = replay_v2(
        _V1._CORE, mount, params, cdir, say, want_hook=False)
    wall_a = time.perf_counter() - t0
    if records_a is None:
        return 2
    say("  replaying again for the intra-process determinism self-check ...")
    t1 = time.perf_counter()
    records_b, per_b, _ = replay_v2(
        _V1._CORE, mount, params, cdir, say, want_hook=False)
    wall_b = time.perf_counter() - t1
    if records_b is None:
        return 2
    if records_a != records_b:
        say("FAIL: the two replays diverged (frame records differ) -- the "
            "environment is not deterministic; do NOT write the reference.")
        return 2
    if per_a != per_b:
        say("FAIL: per-capture stats diverged between the two replays.")
        return 2
    ref = {
        "schema": _SCHEMA,
        "generated": _generated_block(),
        "controller": _V1._controller_block(mount, params),
        "captures": _V1._captures_block(cdir, per_a),
        "n_frames": len(records_a),
        "frames": records_a,
    }
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n")
    say("  %d frames, replay A %.1f s, replay B %.1f s, "
        "self-check: record-identical" % (len(records_a), wall_a, wall_b))
    say("  wrote %s (%.1f MB)" % (REFERENCE,
                                   REFERENCE.stat().st_size / 1048576.0))
    if warn_a:
        say("  warnings seen during replay: %d (first: %s)"
            % (len(warn_a), warn_a[0]))
    return 0


def _check_one(i: int, rec: dict, refrec: dict, live: bool,
               mismatches: list[str]) -> None:
    """Compare one frame record against its reference entry."""
    label = rec.get("cap", "?") + ":%s" % rec.get("i", i)
    for key in ("t", "pd", "empty", "rebound", "no_cloud", "regime"):
        if rec.get(key) != refrec.get(key):
            mismatches.append("    #%d %s  %s: ref=%r got=%r"
                              % (i, label, key, refrec.get(key), rec.get(key)))
    if rec.get("cmd") != refrec.get("cmd"):
        mismatches.append("    #%d %s  cmd: ref=%r got=%r"
                          % (i, label, refrec.get("cmd"), rec.get("cmd")))
    if rec.get("debug") != refrec.get("debug"):
        mismatches.append("    #%d %s  last_debug: ref=%r... got=%r..."
                          % (i, label, refrec.get("debug", [])[:4],
                             rec.get("debug", [])[:4]))
    if live:
        want = refrec.get("regime")
        got = rec.get("hook")
        if want is None:
            ok = got == ["n"]
        else:
            ok = isinstance(got, list) and len(got) == 3 \
                and got[1:] == want
        if not ok:
            mismatches.append("    #%d %s  hook: ref regime=%r got hook=%r"
                              % (i, label, want, got))


def run_check(captures_dir: str | None = None, say=print,
              live: bool = False) -> tuple[bool, str]:
    """Check: replay everything and demand bit-exact equality.

    Pinned mode (default): replays the 6ac3f0a harness core and compares
    against the committed reference (regime pairs from the mirror).
    Live mode (--live): replays the WORKTREE core; the regime pairs are
    read from the last_behavior_path hook and the full record (command +
    last_debug + flags, and the mirror) must still match the reference --
    this is the Part-B refactor proof.
    """
    lines: list[str] = []

    def say2(s: str, **_kw) -> None:
        lines.append(s)
        say(s, flush=True)

    try:
        cdir = _V1.find_captures_dir(captures_dir)
    except FileNotFoundError as exc:
        return False, str(exc)
    if live:
        core = _load_live_core()
        mount, params = _extract_live_config(core)
        probe = core.ControllerCore(mount, params)
        if not hasattr(probe, "last_behavior_path"):
            say2("FAIL: the live core has no last_behavior_path hook -- "
                 "live mode only validates the Part-B refactor.  (If the "
                 "refactor is not in place yet, run without --live.)")
            return False, "\n".join(lines)
        want_hook = True
        core_desc = "live worktree core"
    else:
        core = _V1._CORE
        mount, params = _V1.extract_node_config(core)
        want_hook = False
        core_desc = "pinned 6ac3f0a harness core"
    say2("characterization v2 reference: CHECK (%s)" % core_desc)
    say2("  captures dir : %s" % cdir)
    say2("  threads      : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _V1._THREAD_ENV))
    if not REFERENCE.is_file():
        say2("FAIL: reference missing: %s" % REFERENCE)
        say2("  generate it explicitly with:")
        say2("  python3 %s --write-reference"
             % (_HERE / "replay_reference_v2.py"))
        return False, "\n".join(lines)
    t0 = time.perf_counter()
    records, per_capture, warn = replay_v2(
        core, mount, params, cdir, say2, want_hook)
    wall = time.perf_counter() - t0
    if records is None:
        say2("FAIL: per-frame mirror assertion failed (see above)")
        return False, "\n".join(lines)
    ref = json.loads(REFERENCE.read_text())
    problems: list[str] = []
    if ref.get("schema") != _SCHEMA:
        problems.append("reference schema %r != %d"
                        % (ref.get("schema"), _SCHEMA))
    if ref.get("captures") != _V1._captures_block(cdir, per_capture):
        problems.append("capture inputs differ (SHA-256/frame counts changed)"
                        " -> regenerate with --write-reference")
    if ref.get("controller") != _V1._controller_block(mount, params):
        problems.append("ControllerParams/LidarMount differ from the "
                        "reference (scripts/racer.py defaults changed?)"
                        " -> regenerate with --write-reference")
    if ref.get("n_frames") != len(records):
        problems.append("frame count changed: %s != %s"
                        % (ref.get("n_frames"), len(records)))
    mismatches: list[str] = []
    ref_frames = ref.get("frames", [])
    for i, (rec, refrec) in enumerate(zip(records, ref_frames)):
        _check_one(i, rec, refrec, live, mismatches)
    gen = ref.get("generated", {})
    say2("  %d frames replayed in %.1f s; numpy %s (reference: %s); "
         "warnings: %d"
         % (len(records), wall, np.__version__, gen.get("numpy", "?"),
            len(warn)))
    if warn:
        seen = sorted(set(warn))
        say2("  first warnings: %s" % "; ".join(seen[:3]))
    if problems or mismatches:
        for p in problems:
            say2("  PROBLEM: %s" % p)
        say2("  first divergences (frame records):")
        say2("\n".join(mismatches[:10]) or "    (none listed)")
        return False, ("\n".join(lines) + "\nFAIL: %d/%d frame records "
                       "differ or inputs are stale"
                       % (len(mismatches), len(records)))
    say2("PASS: %d/%d frames bit-exact vs %s"
         % (len(records), len(records), REFERENCE))
    return True, "\n".join(lines)


class ReplayReferenceV2Tests(unittest.TestCase):
    """Tooling hook (``python3 -m unittest``); direct invocation is main()."""

    def test_frames_bit_exact(self):
        ok, report = run_check()
        self.assertTrue(ok, report)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    capdir = None
    if "--captures-dir" in argv:
        capdir = argv[argv.index("--captures-dir") + 1]
    if "--write-reference" in argv:
        return run_write(capdir)
    ok, _report = run_check(capdir, live="--live" in argv)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
