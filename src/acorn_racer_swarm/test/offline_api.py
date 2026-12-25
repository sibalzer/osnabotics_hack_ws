#!/usr/bin/env python3
"""Shared offline API / data contract for acorn_racer_swarm work packages.

Pure Python + numpy; no ROS imports, no simulator, no evaluator access.
Production controller modules may use these dataclasses or equivalent
dicts/objects with the same attributes; offline workers can work against
stubs of the other packages using exactly these types.

Ground truth fields exist ONLY in OfflineScene/SceneFrame for offline
simulation and scoring.  No runtime/planner module may read ``pose`` in
world coordinates or ``centerline_gt``; runtime receives only robot-frame
sensor-derived data plus odometry-derived robot state/trail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


# ---------------------------------------------------------------------------
# Robot-frame perception inputs (only robot sensors / odometry at runtime)
# ---------------------------------------------------------------------------

@dataclass
class Obstacles:
    """Ground-cleaned obstacle returns in the robot base frame.

    Attributes:
        stamp: monotonic/ROS timestamp seconds.
        xy: (N, 2) float64, x forward, y left, metres.
        height: optional (N,) height above local ground, metres.
        source: provenance tag for diagnostics ("scan" / "map").
    """

    stamp: float
    xy: np.ndarray
    height: np.ndarray | None = None
    source: str = "scan"

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(-1, 2)
        if self.height is not None:
            self.height = np.asarray(self.height, dtype=np.float64).reshape(-1)


@dataclass
class MapSnapshot:
    """Snapshot of the rolling local obstacle map, expressed in robot frame.

    Attributes:
        stamp: timestamp of last map update.
        resolution: cell size in metres.
        xy: (M, 2) occupied cell centres in robot base frame (x forward,
            y left).  A planner can treat these as obstacle point cloud.
        confidence: optional (M,) weights in [0, 1].
        frame: always "robot" for snapshots consumed by planners.
    """

    stamp: float
    resolution: float
    xy: np.ndarray
    confidence: np.ndarray | None = None
    frame: str = "robot"

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(-1, 2)
        if self.confidence is not None:
            self.confidence = np.asarray(self.confidence, dtype=np.float64).reshape(-1)


@dataclass
class PoseTrailSnapshot:
    """Short odometry pose history, odometry frame: columns x, y, yaw."""

    stamp: float
    poses: np.ndarray

    def __post_init__(self) -> None:
        self.poses = np.asarray(self.poses, dtype=np.float64).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Corridor path (shared foundation for MPPI A/B and pure-pursuit intermediate)
# ---------------------------------------------------------------------------

@dataclass
class CorridorPath:
    """Short smooth corridor centreline from robot toward safely visible edge.

    Attributes:
        stamp: generation timestamp.
        valid: True only when a safe, sufficiently long path was produced.
        points_xy: (M, 2) robot-frame waypoints ordered near -> far; M may be
            zero for invalid path.  No world/track-goal assumptions.
        quality: [0, 1] geometric quality/clearance score.
        confidence: [0, 1] confidence/validity score (rows visible, continuity).
        speed_limit_hint: optional m/s upper hint, lower near blind/ambiguous
            sections or tight curvature; None = planner decides.
        reason: optional diagnostic failure/limit reason.
    """

    stamp: float
    valid: bool
    points_xy: np.ndarray
    quality: float = 0.0
    confidence: float = 0.0
    speed_limit_hint: float | None = None
    reason: str | None = None
    frame: str = "robot"

    def __post_init__(self) -> None:
        self.points_xy = np.asarray(self.points_xy, dtype=np.float64).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Planner output (all candidate planners produce this)
# ---------------------------------------------------------------------------

@dataclass
class PlannerOutput:
    """One controller step output; (v, omega) in robot base frame."""

    stamp: float
    v: float
    omega: float
    source: str
    valid: bool = True
    cost: float | None = None
    runtime_ms: float = 0.0
    fallback: bool = False
    debug: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Interfaces (duck-typed; pure Python functions/methods)
# ---------------------------------------------------------------------------

class LocalMapLike(Protocol):
    """Rolling local obstacle map prototype."""

    def reset(self) -> None:
        ...

    def update(self, obstacles: Obstacles, pose: np.ndarray, stamp: float,
               *, free_rays: np.ndarray | None = None) -> None:
        """Accumulate current scan; TTL expire and free-ray clear cells."""

    def snapshot(self, pose: np.ndarray) -> MapSnapshot:
        """Return occupied cells in robot frame for the planner."""


class CorridorPathBuilderLike(Protocol):
    """Corridor path generator prototype."""

    def reset(self) -> None:
        ...

    def compute(self, stamp: float, obstacles: Obstacles,
                map_snapshot: MapSnapshot | None,
                pose: np.ndarray, pose_trail: PoseTrailSnapshot | None,
                params: Any) -> CorridorPath:
        ...


class PlannerLike(Protocol):
    """Local planner prototype returning (v, omega) wrapper."""

    def reset(self) -> None:
        ...

    def compute(self, stamp: float, obstacles: Obstacles,
                map_snapshot: MapSnapshot | None,
                corridor_path: CorridorPath | None,
                pose: np.ndarray, pose_trail: PoseTrailSnapshot | None,
                params: Any) -> PlannerOutput:
        ...


# ---------------------------------------------------------------------------
# Common offline scenes (ground truth ONLY for offline simulation/scoring)
# ---------------------------------------------------------------------------

@dataclass
class SceneFrame:
    """One synthetic/recorded frame for offline comparison.

    ``pose`` and ``centerline_gt`` are ground-truth offline test fields and
    must NEVER be passed to runtime/controller modules.  Runtime inputs are
    ``obstacles`` (ground-cleaned, robot frame), optional raw sensor
    ``cloud_xyz`` in robot frame (for testing ground models), and the
    odometry-derived state/trail supplied by the harness.
    """

    stamp: float
    pose: np.ndarray                 # (x, y, yaw) world/frame GT for simulator only
    obstacles: Obstacles             # ground-cleaned robot-frame obstacle returns
    cloud_xyz: np.ndarray | None = None  # optional raw robot-frame lidar xyz (N,3)
    path_gt_xy: np.ndarray | None = None  # (M,2) world centerline advance GT (metrics only)
    cmd_prev: tuple[float, float] = (0.0, 0.0)


@dataclass
class OfflineScene:
    """A common offline scenario defining robot motion/obstacles over time."""

    name: str
    kind: str
    width: float
    length: float
    frames: list[SceneFrame]
    ground_truth: dict[str, Any] = field(default_factory=dict)
