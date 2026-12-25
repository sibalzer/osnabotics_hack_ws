#!/usr/bin/env python3
"""Offline comparison harness: simulate a skid-steer robot through scenes.

Contract (see ``offline_api.py``):

* A planner is any object with ``reset()`` and
  ``compute(stamp, obstacles, map_snapshot, corridor_path, pose, pose_trail,
  params) -> PlannerOutput`` (the shared API), or a bare callable
  ``(obstacles, pose, stamp) -> (v, w)`` wrapped by :func:`wrap_callable`.
  Stubs/adapters included here: :class:`StubPlanner`, :class:`ZeroPlanner`,
  :class:`CoreArcAdapter` (read-only wrapper for the worktree core's
  curvature-arc planner in ``scripts/core.py``).
* The harness feeds planners ONLY robot-frame sensor data plus the
  odometry-derived pose/trail.  Scene ground truth (centreline/margins/goal/
  slip) is used exclusively for scoring and is never passed to a planner.
* Every planner is bound by the SAME outer-wheel speed cap before
  integration:  ``|v| <= max_speed - k_outer_wheel * |w|``
  (``k_outer_wheel`` identical to ``scripts/core.py``), plus
  ``|v| <= max_speed`` and ``|w| <= max_turn_rate``.

Run one scene/planner pair:

    result = simulate(scene, planner, dt=0.1, max_steps=400)

Compare several planners on the same scenes/params:

    results = compare(planner_names, scene_names, dt=0.1, max_steps=400)
    print(render_table(results))
    save_json(results, "compare.json")
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from offline_api import (  # noqa: E402
    Obstacles,
    PlannerOutput,
    PoseTrailSnapshot,
)
from offline_scenes import (  # noqa: E402
    LIDAR_MIN_RANGE,
    LIDAR_RANGE,
    _load_core_module,
    all_scene_names,
    build,
    robot_frame_obstacles,
)


# ---------------------------------------------------------------------------
# Common command bounds (identical for every planner)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CommandBounds:
    """Outer-wheel / skid-steer caps applied to EVERY planner's output.

    ``k_outer_wheel`` mirrors ``ControllerParams.k_outer_wheel`` in
    ``scripts/core.py`` (0.35 m half-track over 2 * 0.94 m wheelbase factor),
    so the simulated robot and the production controller share one cap.
    """

    max_speed: float = 3.0            # m/s, |v| cap and outer-wheel base
    max_turn_rate: float = 3.5        # rad/s, |w| cap
    k_outer_wheel: float = 0.35 / (2.0 * 0.94)
    footprint_radius: float = 0.35   # m, collision footprint (planner margin)

    def clip(self, v: float, w: float) -> tuple[float, float]:
        w = float(np.clip(w, -self.max_turn_rate, self.max_turn_rate))
        v = float(np.clip(v, -self.max_speed, self.max_speed))
        cap = self.max_speed - self.k_outer_wheel * abs(w)
        v = max(min(v, cap), -cap)
        return v, w


class SkidSim:
    """Skid-steer integrator with an optional understeer slip model.

    Slip model (deterministic, scene ``slip`` factor s in [0, 1)): the
    heading integrates the full commanded turn rate, while the velocity
    direction lags the heading by ``psi = s * w`` (clamped to +/-0.5 rad) --
    a classic steady-state slip angle.  At ``s = 0`` the robot is a perfect
    skid-steer model.
    """

    def __init__(self, pose: np.ndarray, slip: float = 0.0):
        self.pose = np.asarray(pose, dtype=np.float64).copy()
        self.slip = float(slip)

    def step(self, v: float, w: float, dt: float) -> None:
        yaw = self.pose[2]
        psi = float(np.clip(self.slip * w, -0.5, 0.5))
        self.pose[0] += v * np.cos(yaw + psi) * dt
        self.pose[1] += v * np.sin(yaw + psi) * dt
        self.pose[2] = float(np.arctan2(np.sin(yaw + w * dt),
                                         np.cos(yaw + w * dt)))


# ---------------------------------------------------------------------------
# Planner stubs / adapters
# ---------------------------------------------------------------------------

class StubPlanner:
    """API-conformant constant-command planner (harness baseline)."""

    name = "stub"

    def __init__(self, v: float = 1.0, w: float = 0.0):
        self.v0 = float(v)
        self.w0 = float(w)
        self.name = f"stub(v={self.v0:g},w={self.w0:g})"

    def reset(self) -> None:
        pass

    def compute(self, stamp, obstacles, map_snapshot, corridor_path,
                pose, pose_trail, params) -> PlannerOutput:
        return PlannerOutput(stamp, self.v0, self.w0, source=self.name)


class ZeroPlanner(StubPlanner):
    name = "zero"

    def __init__(self):
        super().__init__(0.0, 0.0)


def wrap_callable(fn, name: str = "callable") -> "CallablePlanner":
    """Adapt a bare ``fn(obstacles, pose, stamp) -> (v, w)`` to the API."""

    class CallablePlanner:
        def __init__(self):
            self.name = name

        def reset(self) -> None:
            pass

        def compute(self, stamp, obstacles, map_snapshot, corridor_path,
                     pose, pose_trail, params) -> PlannerOutput:
            v, w = fn(obstacles, pose, stamp)
            return PlannerOutput(stamp, float(v), float(w),
                                  source=name, valid=True)

    return CallablePlanner()


class CoreArcAdapter:
    """Read-only wrapper for ``scripts/core.py``'s curvature-arc planner.

    Feeds the core a synthetic sensor cloud (flat-ground returns plus the
    scene's obstacle points lifted to their heights) expressed in the lidar
    sensor frame, and reads back ``(v, w)``.  The core module is imported
    from the worktree and never modified.
    """

    name = "core_arc"

    def __init__(self, core_mod=None, mount=None, params=None):
        self.core_mod = core_mod or _load_core_module()
        self.mount = mount or self.core_mod.LidarMount()
        self._params = params or self.core_mod.ControllerParams()
        self.core = self.core_mod.ControllerCore(self.mount, self._params)
        self._dist = 0.0
        self._last_pose: np.ndarray | None = None

    def reset(self) -> None:
        self.core.reset()
        self._dist = 0.0
        self._last_pose = None

    def compute(self, stamp, obstacles, map_snapshot, corridor_path,
                pose, pose_trail, params) -> PlannerOutput:
        pose = np.asarray(pose, dtype=np.float64)
        if self._last_pose is not None:
            self._dist += float(np.linalg.norm(pose[:2] - self._last_pose[:2]))
        self._last_pose = pose.copy()
        cloud = self._synthetic_cloud(obstacles)
        v, w = self.core.process(cloud, float(stamp), pose=pose,
                                 path_distance=self._dist)
        return PlannerOutput(stamp, float(v), float(w), source=self.name,
                              valid=True)

    def _synthetic_cloud(self, obstacles: Obstacles) -> np.ndarray:
        p = self._params
        # Flat-ground returns in the robot frame (z = 0) under everything.
        gx = np.arange(0.45, min(9.0, p.ground_range), p.ground_cell_size)
        gy = np.arange(-8.0, 8.0 + 1e-9, p.ground_cell_size)
        gxg, gyg = np.meshgrid(gx, gy)
        ground = np.column_stack((gxg.ravel(), gyg.ravel(),
                                  np.zeros(gxg.size)))
        if obstacles is not None and obstacles.xy.size > 0:
            h = obstacles.height
            if h is None:
                h = np.full(len(obstacles.xy), 0.6)
            pts = np.column_stack((obstacles.xy, h))
            cloud = np.vstack((ground, pts))
        else:
            cloud = ground
        m = self.mount
        rot = self.core_mod.rotation_matrix(m.roll, m.pitch, m.yaw)
        origin = np.array([m.x, m.y, m.z], dtype=np.float64)
        return (cloud - origin) @ rot


def ensure_planner(obj) -> object:
    """Accept API objects or bare callables; always expose .reset/.compute/.name."""
    if hasattr(obj, "reset") and hasattr(obj, "compute"):
        if not hasattr(obj, "name"):
            obj.name = type(obj).__name__
        return obj
    if callable(obj):
        return wrap_callable(obj)
    raise TypeError(f"not a planner: {obj!r}")


def get_planner(name: str):
    """Fresh planner instance by registry name."""
    if name == "stub":
        return StubPlanner()
    if name == "zero":
        return ZeroPlanner()
    if name == "core_arc":
        return CoreArcAdapter()
    raise KeyError(f"unknown planner {name!r}; known: stub, zero, core_arc")


PLANNER_NAMES = ("stub", "zero", "core_arc")


# ---------------------------------------------------------------------------
# Simulation / scoring
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    planner: str
    scene: str
    ok: bool
    reason: str = ""
    steps: int = 0
    duration_s: float = 0.0
    progress_m: float = 0.0          # arclength along GT centreline
    progress_frac: float = 0.0
    reached_goal: bool = False
    collisions: int = 0              # collision events (entering footprint)
    min_clearance_m: float = float("inf")
    mean_clearance_m: float = float("inf")
    path_valid_frac: float = 0.0     # share of steps with valid, non-fallback output
    path_jumps: int = 0              # trajectory steps longer than the jump bound
    max_jump_m: float = 0.0
    runtime_ms_mean: float = 0.0
    runtime_ms_max: float = 0.0
    runtime_ms_p50: float = 0.0
    runtime_s_total: float = 0.0
    final_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    trajectory: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    def as_row(self) -> dict:
        return {
            "planner": self.planner,
            "scene": self.scene,
            "ok": self.ok,
            "reason": self.reason,
            "steps": self.steps,
            "duration_s": round(self.duration_s, 3),
            "progress_m": round(self.progress_m, 3),
            "progress_frac": round(self.progress_frac, 4),
            "reached_goal": self.reached_goal,
            "collisions": self.collisions,
            "min_clearance_m": None if not np.isfinite(self.min_clearance_m)
            else round(float(self.min_clearance_m), 4),
            "mean_clearance_m": None if not np.isfinite(self.mean_clearance_m)
            else round(float(self.mean_clearance_m), 4),
            "path_valid_frac": round(self.path_valid_frac, 4),
            "path_jumps": self.path_jumps,
            "max_jump_m": round(self.max_jump_m, 4),
            "runtime_ms_mean": round(self.runtime_ms_mean, 3),
            "runtime_ms_max": round(self.runtime_ms_max, 3),
            "runtime_ms_p50": round(self.runtime_ms_p50, 3),
            "runtime_s_total": round(self.runtime_s_total, 3),
            "final_pose": [round(c, 4) for c in self.final_pose],
        }


def _progress(cl: np.ndarray, arcs: np.ndarray, xy: np.ndarray,
              last_idx: int, window: int = 160) -> tuple[float, int]:
    """Arclength of the windowed nearest-centreline projection."""
    m = len(cl)
    lo = max(0, last_idx - window)
    hi = min(m - 1, last_idx + window)
    d2 = ((cl[lo:hi + 1] - xy) ** 2).sum(axis=1)
    j = int(np.argmin(d2)) + lo
    if j < m - 1:
        a, b = cl[j], cl[j + 1]
        seg = b - a
        l2 = float(seg @ seg)
        if l2 > 1e-12:
            t = float(np.clip(((xy - a) @ seg) / l2, 0.0, 1.0))
            return float(arcs[j] + t * (arcs[j + 1] - arcs[j])), j
    return float(arcs[j]), j


def simulate(scene, planner, *, dt: float = 0.1, max_steps: int = 400,
             bounds: CommandBounds | None = None,
             lidar_min: float = LIDAR_MIN_RANGE,
             lidar_range: float = LIDAR_RANGE,
             jump_m: float = 0.5,
             goal_tol: float = 0.5,
             stall_window: int = 100,
             stall_tol: float = 0.2,
             sim_cls=SkidSim,
             planner_name: str | None = None) -> RunResult:
    """Run one planner through one scene and score it (GT used for metrics only)."""
    planner = ensure_planner(planner)
    name = planner_name or getattr(planner, "name", "planner")
    bounds = bounds or CommandBounds()
    planner.reset()

    slip = float(getattr(scene, "slip", 0.0))
    sim = sim_cls(scene.start_pose, slip)
    cl = scene.centerline
    arcs = scene.arc_s
    obs_w = scene.obstacle_points
    obs_r = scene.obstacle_r
    goal = scene.goal

    traj = np.empty((max_steps + 1, 3), dtype=np.float64)
    traj[0] = sim.pose
    prev_clear = float("inf")
    last_idx = 0
    trail: list[np.ndarray] = [sim.pose.copy()]
    clear_hist: list[float] = []
    valid_hits = 0
    jump_count = 0
    max_jump = 0.0
    last_ms: list[float] = []
    res = RunResult(planner=name, scene=scene.name, ok=True)
    i = 0
    reason = ""

    def clearance_at(pose: np.ndarray) -> float:
        d2 = ((obs_w[:, :2] - pose[:2]) ** 2).sum(axis=1)
        return float((np.sqrt(d2) - obs_r).min())

    while i < max_steps:
        i += 1
        t = (i - 1) * dt
        pose = sim.pose
        xy_obs, heights = robot_frame_obstacles(scene, pose, lidar_min, lidar_range)
        obstacles = Obstacles(t, xy_obs, height=heights, source="synthetic")
        trail_snap = PoseTrailSnapshot(t, np.asarray(trail, dtype=np.float64))

        t0 = time.perf_counter()
        out = planner.compute(t, obstacles, None, None, sim.pose, trail_snap, None)
        last_ms.append((time.perf_counter() - t0) * 1000.0)

        if out is None or not out.valid:
            v, w = 0.0, 0.0
        else:
            v, w = out.v, out.omega
            if not (np.isfinite(v) and np.isfinite(w)):
                res.ok = False
                reason = f"non-finite command at step {i}: v={v}, w={w}"
                break
        valid_hits += 1 if (out is not None and out.valid
                            and not getattr(out, "fallback", False)) else 0
        v, w = bounds.clip(v, w)

        sim.step(v, w, dt)
        traj[i] = sim.pose
        trail.append(sim.pose.copy())

        # Path-jump metric: displacement this step vs. a sane speed bound.
        disp = float(np.linalg.norm(traj[i, :2] - traj[i - 1, :2]))
        if disp > max(jump_m, abs(v) * dt * 1.1 + 0.02):
            jump_count += 1
            max_jump = max(max_jump, disp)

        clear = clearance_at(sim.pose)
        clear_hist.append(clear)
        res.min_clearance_m = min(res.min_clearance_m, clear)
        if clear < 0.0 and prev_clear >= 0.0:
            res.collisions += 1
            res.ok = False
            reason = (f"collision at step {i} (clearance {clear:.3f} m, "
                      f"pose {sim.pose[0]:.2f},{sim.pose[1]:.2f})")
            prev_clear = clear
            break
        prev_clear = clear

        res.progress_m, last_idx = _progress(cl, arcs, sim.pose[:2], last_idx)
        if float(np.linalg.norm(sim.pose[:2] - goal)) <= goal_tol:
            res.reached_goal = True
            break
        # Stall break: no net motion over the recent window (dead ends, holds).
        if i >= stall_window:
            span = float(np.linalg.norm(sim.pose[:2] - traj[i - stall_window, :2]))
            if span < stall_tol:
                reason = f"stalled after {i} steps"
                break

    res.steps = i
    res.duration_s = i * dt
    res.reason = reason
    res.progress_frac = res.progress_m / max(scene.length, 1e-9)
    res.mean_clearance_m = float(np.mean(clear_hist)) if clear_hist else float("inf")
    res.path_valid_frac = valid_hits / max(i, 1)
    res.path_jumps = jump_count
    res.max_jump_m = max_jump
    if last_ms:
        arr = np.asarray(last_ms)
        res.runtime_ms_mean = float(arr.mean())
        res.runtime_ms_max = float(arr.max())
        res.runtime_ms_p50 = float(np.percentile(arr, 50))
        res.runtime_s_total = float(arr.sum() / 1000.0)
    res.final_pose = (float(sim.pose[0]), float(sim.pose[1]), float(sim.pose[2]))
    res.trajectory = traj[:i + 1]
    return res


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(planner_names: list[str] | tuple[str, ...],
            scene_names: list[str] | tuple[str, ...] | None = None,
            *, dt: float = 0.1, max_steps: int = 400,
            bounds: CommandBounds | None = None,
            **sim_kwargs) -> list[RunResult]:
    """Run every (planner, scene) pair under identical scene/params."""
    scenes = list(scene_names) if scene_names else all_scene_names()
    results: list[RunResult] = []
    for scene_name in scenes:
        for planner_name in list(planner_names):
            scene = build(scene_name)
            planner = get_planner(planner_name)
            results.append(simulate(scene, planner, dt=dt, max_steps=max_steps,
                                    bounds=bounds, **sim_kwargs))
    return results


def render_table(results: list[RunResult]) -> str:
    """Aligned plain-text comparison table."""
    cols = [("planner", 18), ("scene", 17), ("steps", 5), ("progress_m", 10),
            ("prog%", 7), ("goal", 4), ("coll", 4), ("minclr", 8),
            ("valid%", 7), ("jumps", 5), ("ms50", 7), ("msMax", 7),
            ("rt_s", 7)]
    header = "  ".join(f"{h:<{w}}" for h, w in cols)
    lines = [header, "-" * len(header)]
    for r in results:
        row = (f"{r.planner:<18}", f"{r.scene:<16}", f"{r.steps:<5}",
               f"{r.progress_m:<10.2f}", f"{100 * r.progress_frac:<6.1f}",
               f"{'y' if r.reached_goal else '-':<4}", f"{r.collisions:<4}",
               f"{r.min_clearance_m:<8.3f}" if np.isfinite(r.min_clearance_m)
               else f"{'inf':<8}",
               f"{100 * r.path_valid_frac:<6.1f}", f"{r.path_jumps:<5}",
               f"{r.runtime_ms_p50:<7.2f}", f"{r.runtime_ms_max:<7.2f}",
               f"{r.runtime_s_total:<7.3f}")
        lines.append("  ".join(row))
        if r.reason:
            lines.append(f"    reason: {r.reason}")
    return "\n".join(lines)


def save_json(results: list[RunResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rows": [r.as_row() for r in results]},
                               indent=2))
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", default=",".join(all_scene_names()),
                    help="comma-separated scene names")
    ap.add_argument("--planners", default="stub,core_arc",
                    help="comma-separated planner names")
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--json", default=None, help="write table rows to this path")
    args = ap.parse_args(argv)

    results = compare(args.planners.split(","), args.scenes.split(","),
                      dt=args.dt, max_steps=args.steps)
    print(render_table(results))
    if args.json:
        print(f"wrote {save_json(results, args.json)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
