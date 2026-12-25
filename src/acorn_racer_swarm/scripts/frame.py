#!/usr/bin/env python3
"""The per-frame perception artefact carrier of the ACORN swarm controller.

``Frame`` is the single object the perception phase hands to the planner
seam and the behaviour step (the process() decomposition, see the ADRs
under ``docs/adr/``).  It is frozen and deliberately limited to per-frame
artefacts: no raw input cloud (perception consumes it and carries only
the transformed robot-frame points), no ``open_space`` flag (derived from
an empty obstacle set exactly as before), no debug mapping, no mutable
state -- all mutable controller state and the pinned ``last_debug``
contract stay on ``ControllerCore`` under their existing names.  In
particular the planner's free distance (``last_free``) is NOT a Frame
field: it is written by the planner and read by the behaviour-side sheep
release gate, so it stays the existing controller attribute.

Arrays are shared read-only references (no defensive copies: bit-equality
and runtime neutrality depend on the existing values); ``frozen=True``
prevents attribute rebinding, and consumers treat the array contents as
read-only.  The optional pose/height fields keep their existing ``None``
forms.

Import contract: this module works both as a top-level module next to
``core.py`` (``import frame`` from ``scripts/``) and as a package module
(``from . import frame``); it imports nothing from ``core`` -- only the
standard library and numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One perception frame: the per-frame artefacts only.

    ``robot_pts``            lidar points transformed into the robot frame
    ``ground_coeff``         retained ground-plane coefficients
    ``ground_heights``       optional per-point heights above the local
                             ground model (``None`` on the plane path)
    ``obstacles``            extracted obstacle points (an empty set means
                             open space, exactly as before)
    ``local_ground_cells``   local-ground support-cell count
    ``now``                  frame timestamp
    ``pose_xy``              optional planar odometry position
    ``pose_yaw``             optional odometry yaw
    ``path_distance``        accumulated odometry distance
    """

    robot_pts: np.ndarray
    ground_coeff: np.ndarray | None
    ground_heights: np.ndarray | None
    obstacles: np.ndarray
    local_ground_cells: int
    now: float
    pose_xy: tuple[float, float] | None
    pose_yaw: float | None
    path_distance: float
