#!/usr/bin/env python3
"""The planner-seam adapter for the MPPI arms (process() decomposition).

Implements the v0.5 :class:`planner.Planner` protocol
(``plan(Frame) -> PlanDecision``) on top of the lazy-imported MPPI arm
instance parked on the controller (``c._mppi_planner``: the
``mppi_planner.MppiPlanner`` old arm for ``planner_name="mppi"`` or the
``mppi_fast_planner.MppiFastPlanner`` fast arm for
``planner_name="mppi_fast"``).  The adapter carries the reference
``_mppi_command`` / ``_mppi_trace`` / ``_mppi_annotate_debug`` semantics
verbatim (c395e28 core wiring) and finalizes the per-frame debug exactly
where :meth:`planner.ArcPlanner.plan` runs it: after the decision
(``lgs`` always; ``gg`` / ``mr`` / ``sd`` only with the start-escape
guard on).

Per-frame contract (one cloud frame in an MPPI mode):

* **MPPI-issued frame** -- the arm's (v, omega) is written to
  ``c.last_command`` together with the heading memory (``prev_kappa``
  from the implied curvature, clipped to the arm's own kappa bound;
  ``filtered_omega``), and the MPPI canonical debug dict is written
  (``k`` / ``kc`` / ``free`` None, no ``g`` key, the mp_* trace keys
  incl. ``mp_dg``).  ``c.last_free`` is NOT updated (the arm does not
  score a corridor arc this frame; the sheep-release gate keeps
  reading the last arc-scored frame's value).
* **Open space** (empty obstacle set) -- the arm's fast path runs first
  (it clears the warm-start population, documented plan behaviour), then
  the canonical arc open-space path issues: MPPI mode delegates the
  frame to the arc planner, exactly as the reference wiring did.
* **Fallback** -- the arc takeover issues the frame (the arc path's raw
  (v, w) is bit-exact), the cumulative ``c._mppi_fallbacks`` counter
  increments by exactly one, and the arc canonical debug gets the mp_*
  trace keys ADDED (the arc raw command itself is untouched).

In every branch the inert ``c.last_mppi`` hook carries exactly the eight
documented keys (``issued`` / ``reason`` / ``fallback`` / ``n_valid`` /
``min_dist`` / ``elapsed_ms`` / ``degraded`` / ``solution``) per cloud
frame in an MPPI mode; in arc mode the hook stays ``None``.

Import contract: this module works both as a top-level module next to
``core.py`` (``import mppi_adapter`` from ``scripts/``) and as a package
module (``from . import mppi_adapter``); it imports nothing from
``core`` -- only numpy and the sibling ``frame`` / ``planner`` modules.
The controller is duck-typed: :class:`MppiPlannerAdapter` holds the
plain object and reads/writes the existing attribute names (the
compatible ``last_mppi`` / ``_mppi_fallbacks`` hooks, the arm instance
``_mppi_planner``, and the arc state the delegation paths write).
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from . import frame, planner  # type: ignore
except ImportError:  # pragma: no cover - flat layout / direct execution
    import frame, planner  # type: ignore

PlanDecision = planner.PlanDecision
command_from_obstacles = planner.command_from_obstacles
side_distances = planner.side_distances


class MppiPlannerAdapter:
    """The planner seam for the MPPI arms.

    See the module docstring for the per-frame contract.  :meth:`plan`
    runs the arm once per cloud frame (``plan(obstacles, vel, now)``,
    the same call the reference core made), dispatches on the result
    (issued / fallback / open) and then finalizes the frame's debug
    keys exactly where :meth:`planner.ArcPlanner.plan` does.
    """

    def __init__(self, c: Any) -> None:
        self.c = c

    def plan(self, f: frame.Frame) -> PlanDecision:
        c = self.c
        obstacles = f.obstacles
        if obstacles.size == 0 or obstacles.shape[0] == 0:
            # Open space: the arm's fast path clears the warm-start
            # population (documented plan behaviour), then the canonical
            # arc open-space path issues.
            res = c._mppi_planner.plan(
                obstacles, vel=c.last_command, now=f.now)
            self._mppi_trace(res, issued=False)
            decision = command_from_obstacles(
                c, obstacles, f.now, path_distance=f.path_distance)
            self._mppi_annotate_debug()
        else:
            res = c._mppi_planner.plan(
                obstacles, vel=c.last_command, now=f.now)
            if res["fallback"]:
                # Arc takeover: the arc path issues the frame (the raw
                # (v, w) is bit-exact arc output); the cumulative
                # fallback counter increments by exactly one.
                c._mppi_fallbacks += 1
                self._mppi_trace(res, issued=False)
                decision = command_from_obstacles(
                    c, obstacles, f.now, path_distance=f.path_distance)
                self._mppi_annotate_debug()
            else:
                decision = self._mppi_issued(res, obstacles, f)
        # Per-frame debug finalization, exactly where ArcPlanner.plan
        # runs it -- after the decision: the far-gate flag comes from
        # the perception phase (parked on ``c._gg``), the local-model
        # state from the frame's ``ground_heights``, the start latch
        # from ``c._seg_start_done``.
        c.last_debug["lgs"] = f.local_ground_cells
        g = c.start_escape_guard
        if g is not None:
            c.last_debug["gg"] = c._gg
            c.last_debug["mr"] = 1 if f.ground_heights is not None else 0
            c.last_debug["sd"] = int(c._seg_start_done)
        return decision

    def _mppi_issued(self, res: dict, obstacles: np.ndarray,
                     f: frame.Frame) -> PlanDecision:
        """Write one MPPI-issued frame's state (the arm's command)."""
        c = self.c
        p = c.params
        v = float(res["v"])
        omega = float(res["omega"])
        # Continue the heading memory consistently with the arc path (the
        # behaviour layer and an arc-takeover frame both read it): the
        # implied curvature, clipped to the planner's own kappa bound.
        kappa = omega / v if abs(v) > 1e-6 else 0.0
        c.prev_kappa = float(np.clip(kappa, -p.plan_k_max, p.plan_k_max))
        c.filtered_omega = omega
        c.last_command = (v, omega)
        left, right = side_distances(obstacles, p)
        c.last_debug = {
            "n": int(obstacles.shape[0]),
            "gs": c.good_ground_streak,
            "L": round(left, 2), "R": round(right, 2),
            "k": None, "kc": None, "free": None,
            "mp_r": str(res["reason"]),
            "mp_nv": int(res["diag"].get("n_valid", 0)),
            "mp_md": float(res["diag"]["min_dist"]),
            "mp_ms": float(res["diag"]["elapsed_ms"]),
            "mp_fb": c._mppi_fallbacks,
            "mp_dg": bool(res["diag"].get("degraded", False)),
            "v": round(v, 2), "w": round(omega, 2),
        }
        self._mppi_trace(res, issued=True)
        # No arc scoring happened this frame: the decision carries the
        # issued command with no corridor curvature / free distance
        # (``c.last_free`` is intentionally not updated).
        return PlanDecision(command=c.last_command, best_kappa=0.0,
                             best_free=float("inf"))

    def _mppi_trace(self, res: dict, issued: bool) -> None:
        """Inert ``last_mppi`` hook: one dict per mppi-mode cloud frame."""
        diag = res["diag"]
        self.c.last_mppi = {
            "issued": bool(issued),
            "reason": str(res["reason"]),
            "fallback": bool(res["fallback"]),
            "n_valid": int(diag.get("n_valid", 0)),
            "min_dist": float(diag["min_dist"]),
            "elapsed_ms": float(diag["elapsed_ms"]),
            "degraded": bool(diag.get("degraded", False)),
            "solution": res["solution"],  # (K, 2) best controls, else None
        }

    def _mppi_annotate_debug(self) -> None:
        """Add the mp_* trace keys to the arc path's canonical debug."""
        c = self.c
        lm = c.last_mppi
        c.last_debug.update({
            "mp_r": lm["reason"],
            "mp_nv": lm["n_valid"],
            "mp_md": lm["min_dist"],
            "mp_ms": lm["elapsed_ms"],
            "mp_fb": c._mppi_fallbacks,
            "mp_dg": lm["degraded"],
        })
