#!/usr/bin/env python3
"""RViz debug visualization converters for the ACORN swarm controller.

Pure Python + numpy. NO ROS imports: this module turns a
:class:`DebugSnapshot` (controller-owned, robot-sensor/odometry data only,
never ground truth) into plain "message specs" (``TopicMessage`` dataclasses
with dict/array payloads). The ROS binding in ``debug_viz_node.py`` converts
those specs into real ``visualization_msgs.MarkerArray``, ``nav_msgs.Path``,
``nav_msgs.OccupancyGrid`` and ``sensor_msgs.PointCloud2`` messages.

Design rules
------------
* Switch: the :class:`DebugViz` instance is constructed with
  ``enabled=False`` for every scored run. When disabled,
  :meth:`DebugViz.publish` returns ``[]`` -- no specs, no topics, no
  computation beyond the early return. The controller hook in ``racer.py``
  must not even build a :class:`DebugSnapshot` while disabled.
* Frames: robot-frame displays use ``base_link``; odometry-derived
  displays (pose trail, local map grid) use ``odom``. The binding node
  publishes the ``odom -> base_link`` static transform so RViz can place
  robot-frame markers in the world.
* Marker lifecycle: each logical display owns a namespace (``ns``). The
  first emission after a :meth:`DebugViz.reset` sends one ``DELETEALL``
  marker for the topic, then only ``ADD`` markers; marker ids are stable
  per role, and ids that disappear between frames are sent as ``DELETE``.
* No ground truth: the snapshot only carries robot-frame sensor data,
  odometry pose/trail and controller-internal state. The display can
  consume nothing back into the controller (one-way).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

NAMESPACE = "/acorn_debug"

# Canonical display names (RViz "toggleable on its own topic" units) -> topic.
TOPICS: dict[str, str] = {
    "ground_tiles": NAMESPACE + "/ground_tiles",
    "ground_points": NAMESPACE + "/ground_points",
    "obstacle_points": NAMESPACE + "/obstacle_points",
    "ground_method": NAMESPACE + "/ground_method",
    "sheep": NAMESPACE + "/sheep",
    "arcs": NAMESPACE + "/arcs",
    "recovery": NAMESPACE + "/recovery",
    "local_map": NAMESPACE + "/local_map",
    "pose_trail": NAMESPACE + "/pose_trail",
    "corridor": NAMESPACE + "/corridor",
    "corridor_info": NAMESPACE + "/corridor_info",
    "mppi": NAMESPACE + "/mppi",
    "stalks": NAMESPACE + "/stalks",
}
TOPIC_ORDER = list(TOPICS)  # stable publish order

# Display name -> ROS message type used by the binding node.
MSG_TYPES: dict[str, str] = {
    "ground_tiles": "PointCloud2",
    "ground_points": "PointCloud2",
    "obstacle_points": "PointCloud2",
    "ground_method": "MarkerArray",
    "sheep": "MarkerArray",
    "arcs": "MarkerArray",
    "recovery": "MarkerArray",
    "local_map": "OccupancyGrid",
    "pose_trail": "Path",
    "corridor": "Path",
    "corridor_info": "MarkerArray",
    "mppi": "MarkerArray",
    "stalks": "MarkerArray",
}

# Deterministic colour palette (RGBA, each channel 0..1). Ground support
# returns and obstacle points must stay clearly distinguishable.
COLORS: dict[str, tuple[float, float, float, float]] = {
    "ground_points": (0.35, 0.75, 1.00, 0.90),   # light blue
    "obstacle_points": (1.00, 0.35, 0.25, 1.00),  # orange-red
    "ground_low": (0.15, 0.45, 0.85, 1.00),
    "ground_high": (0.95, 0.85, 0.30, 1.00),
    "arc_best": (1.00, 0.95, 0.20, 1.00),
    "text": (0.90, 0.90, 0.95, 1.00),
}

# Ground-tile window (robot frame, metres). 0.25 m tiles over the ground
# fit support range (0.35..9 m ahead, lateral +-5.5 m).
TILE_X0 = -0.5
TILE_X1 = 9.5
TILE_Y0 = -5.5
TILE_Y1 = 5.5
TILE_STEP = 0.25
TILE_MAX_SLOPE = 0.50  # rad/rad slope mapped to full colour ramp

# OccupancyGrid cap for the local-map display (cells per side).
LOCAL_MAP_MAX_CELLS = 128


# ---------------------------------------------------------------------------
# Message spec containers
# ---------------------------------------------------------------------------

@dataclass
class TopicMessage:
    """One debug topic message as plain data (no ROS objects).

    ``payload`` shape depends on ``msg_type``:
    * ``MarkerArray``:    {"markers": [marker_dict, ...]}
    * ``Path``:           {"frame": str, "points": [[x, y, z], ...]}
    * ``OccupancyGrid``:  {"frame": str, "origin": [x, y, 0.0],
                           "size": [w, h], "resolution": float,
                           "data": [int 0..100, ...]}
    * ``PointCloud2``:    {"frame": str} + output of :func:`pack_pointcloud2`
    """

    topic: str
    msg_type: str
    frame: str
    payload: dict


@dataclass
class DebugSnapshot:
    """Controller-owned debug data for one frame (filled ONLY when the
    debug switch is enabled; the display can consume nothing back).

    All fields optional/None so a controller fills only what it has.
    Frames: ``*_xy`` robot-frame (x forward, y left); ``pose_odom`` /
    ``pose_trail`` / ``local_map`` are odometry-derived (``odom`` frame).
    No ground truth may be placed in this dataclass.
    """

    stamp: float

    # 1) ground model
    ground_method: str = "none"            # "plane" | "local25d" | "none"
    ground_plane: Optional[np.ndarray] = None    # (3,) [a, b, c]: z = a*x + b*y + c
    ground_cells: Optional[np.ndarray] = None    # (M, 3) local 2.5D cells x,y,z
    ground_support_xy: Optional[np.ndarray] = None  # (N, 2) fit support points
    ground_streak: int = 0

    # 2) obstacles + sheep
    obstacle_xy: Optional[np.ndarray] = None     # (N, 2)
    obstacle_height: Optional[np.ndarray] = None  # (N,) height above ground
    sheep_clusters: list[dict] = field(default_factory=list)
    sheep_waiting: bool = False
    sheep_waited_s: float = 0.0
    sheep_noticed: int = 0
    sheep_cooldown_s: float = 0.0

    # 3) curvature arc planner
    arc_curvatures: Optional[np.ndarray] = None  # (K,)
    arc_free: Optional[np.ndarray] = None       # (K,)
    arc_scores: Optional[np.ndarray] = None     # (K,)
    arc_best_idx: Optional[int] = None

    # 3b) recovery / spin state (text marker)
    recovery_state: str = "none"
    recovery_text: str = ""

    # 4) optional modules (other worktrees/packages, filled when available)
    local_map: Any = None           # MapSnapshot-like: stamp, resolution, xy (M,2), confidence
    pose_trail: Optional[np.ndarray] = None  # (T, 3) odom frame x, y, yaw
    corridor: Any = None           # CorridorPath-like: valid, points_xy, quality, ...
    mppi: Optional[dict] = None    # {"candidates": [(pts_xy (M,2), cost), ...], "chosen": int|None}
    stalks: Optional[dict] = None  # {"points_xy": (N,2), "rows": [(M,2), ...], "estimates": [str]}

    # odometry (allowed runtime state; NOT ground truth)
    command: tuple[float, float] = (0.0, 0.0)
    pose_odom: Optional[np.ndarray] = None  # (3,) x, y, yaw


# ---------------------------------------------------------------------------
# Deterministic colour helpers (unit-tested)
# ---------------------------------------------------------------------------

def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def quality_color(quality: float) -> tuple[float, float, float, float]:
    """Map a [0, 1] quality/confidence score to a scoring colour.

    Green >= 0.66, amber >= 0.33, red below (deterministic thresholds).
    """
    q = _clamp01(quality)
    if q >= 0.66:
        return (0.20, 0.85, 0.30, 1.00)
    if q >= 0.33:
        return (1.00, 0.80, 0.20, 1.00)
    return (0.95, 0.30, 0.25, 1.00)


def status_color(state: str) -> tuple[float, float, float, float]:
    """Scoring colour for a controller status string."""
    table = {
        "none": (0.30, 0.80, 0.35, 1.00),
        "clear": (0.30, 0.80, 0.35, 1.00),
        "ok": (0.30, 0.80, 0.35, 1.00),
        "waiting": (1.00, 0.45, 0.20, 1.00),
        "hold": (0.95, 0.65, 0.15, 1.00),
        "reverse": (0.95, 0.65, 0.15, 1.00),
        "escape": (0.95, 0.25, 0.45, 1.00),
        "rb_abort": (0.95, 0.25, 0.45, 1.00),
        "orbit": (0.95, 0.25, 0.45, 1.00),
    }
    return table.get(state, (0.60, 0.60, 0.65, 1.00))


def rank_color(rank: int, n: int) -> tuple[float, float, float, float]:
    """Candidate ranking colour: rank 0 = brightest, worst = dimmest."""
    if n <= 1:
        return COLORS["arc_best"]
    t = max(0, int(rank)) / max(n - 1, 1)
    t = min(t, 1.0)
    return (1.00 - 0.60 * t, 0.90 - 0.85 * t, 0.45 - 0.35 * t,
            1.00 - 0.55 * t)


def slope_color(slope: float) -> tuple[float, float, float, float]:
    """Ground-tile colour from local |slope| (rad/rad) and implied height.

    Flat ground is blue; steeper approaches red. Deterministic.
    """
    v = min(1.0, abs(float(slope)) / TILE_MAX_SLOPE)
    return (0.10 + 0.85 * v, 0.55 - 0.35 * v, 0.75 - 0.55 * v, 0.90)


# ---------------------------------------------------------------------------
# PointCloud2 packing (pure; the ROS binding only fills the message)
# ---------------------------------------------------------------------------

def pack_pointcloud2(
    points: np.ndarray,
    intensity: Optional[np.ndarray] = None,
) -> dict:
    """Pack (N, 3) float32 x/y/z (+ optional (N,) float32 intensity) into a
    little-endian PointCloud2 layout spec (xyzI step = 16 bytes)."""
    xyz = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("points must be (N, >=3)")
    xyz = xyz[:, :3]
    if intensity is not None:
        inten = np.ascontiguousarray(np.asarray(intensity, dtype=np.float32)).reshape(-1)
        if inten.shape[0] != xyz.shape[0]:
            raise ValueError("intensity length mismatch")
    else:
        inten = np.zeros(xyz.shape[0], dtype=np.float32)
    data = np.empty((xyz.shape[0], 4), dtype=np.float32)
    data[:, :3] = xyz
    data[:, 3] = inten
    with_int = intensity is not None
    fields = ["x", "y", "z"] + (["intensity"] if with_int else [])
    return {
        "fields": fields,
        "offsets": [4 * i for i in range(len(fields))],
        "data": data.tobytes(),
        "width": int(xyz.shape[0]),
        "height": 1,
        "point_step": 16,
        "row_step": 16 * int(xyz.shape[0]),
        "is_bigendian": False,
    }


# ---------------------------------------------------------------------------
# Snapshot builder (read-only controller access; the hook for main)
# ---------------------------------------------------------------------------

def _ground_support_points(
    robot_pts: np.ndarray, ground_range: float, cell_size: float,
) -> np.ndarray:
    """Debug mirror of core.estimate_ground_plane's support selection.

    Returns the (x, y) of the lowest point per horizontal cell (0.35..range m)
    -- the points that would define the ground model. Recomputed only when
    debug is enabled; never used for control.
    """
    if robot_pts.size == 0:
        return np.empty((0, 2))
    x = robot_pts[:, 0]
    y = robot_pts[:, 1]
    z = robot_pts[:, 2]
    dist = np.hypot(x, y)
    valid = (dist >= 0.35) & (dist <= ground_range) & (z > -1.5) & (z < 2.0)
    if not np.any(valid):
        return np.empty((0, 2))
    x, y, z = x[valid], y[valid], z[valid]
    ix = np.floor(x / cell_size).astype(np.int64)
    iy = np.floor(y / cell_size).astype(np.int64)
    key = ix * 100000 + (iy + 50000)
    order = np.lexsort((z, key))
    _, first = np.unique(key[order], return_index=True)
    idx = order[first]
    return np.column_stack((x[idx], y[idx]))


def recovery_state_text(controller: Any, now: float) -> tuple[str, str]:
    """Derive (state, text) for the recovery/spin text marker.

    Reads only controller-internal bookkeeping and the odometry/lidar
    derived ``last_debug`` dict -- no ground truth.
    """
    p = controller.params
    dbg = controller.last_debug or {}
    state = "none"
    parts: list[str] = []

    esc_until = getattr(controller, "_escape_until", None)
    if esc_until is not None and now < esc_until:
        state = "escape"
        parts.append(
            "SPIN escape %.2f rad/s, %.2f s left"
            % (float(getattr(controller, "_escape_omega", 0.0)),
               esc_until - now))
        parts.append("repeat %d" % int(getattr(controller, "_escape_count", 0)))
    else:
        rev_until = getattr(controller, "_recovery_until", None)
        hold_until = getattr(controller, "_recovery_hold_until", None)
        if rev_until is not None and now < rev_until:
            state = "reverse"
            parts.append(
                "reverse #%d, %.2f s left"
                % (int(getattr(controller, "_recovery_count", 0)), rev_until - now))
            rc = dbg.get("rc")
            if rc is not None:
                parts.append("rear clearance %.2f m" % float(rc))
        elif hold_until is not None and now < hold_until:
            state = "hold"
            parts.append("blocked hold %.2f s left" % (hold_until - now))
        elif dbg.get("rb"):
            state = "rb_abort"
            parts.append("reverse aborted by rear check")
        elif dbg.get("roy"):
            state = "orbit"
            parts.append("orbit detected (odometry)")

    parts.append("rb streak %d/%d" % (
        int(getattr(controller, "_rb_streak", 0)), p.escape_after_rb))
    zero_since = getattr(controller, "_zero_since", None)
    if zero_since is not None and now - zero_since > 0.05:
        parts.append("zero %.1f s" % (now - zero_since))
    if state == "none":
        return state, "recovery: idle (reverses=%d)" % int(
            getattr(controller, "_recovery_count", 0))
    return state, "recovery: " + ", ".join(parts)


def build_snapshot(
    controller: Any,
    *,
    stamp: float,
    pose_odom: Optional[np.ndarray] = None,
    command: Optional[tuple[float, float]] = None,
    robot_pts: Optional[np.ndarray] = None,
    arc: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    local_map: Any = None,
    corridor: Any = None,
    mppi: Optional[dict] = None,
    stalks: Optional[dict] = None,
    ground_cells: Optional[np.ndarray] = None,
    pose_trail: Optional[np.ndarray] = None,
) -> DebugSnapshot:
    """Fill a :class:`DebugSnapshot` from the controller state.

    Strictly read-only with respect to ``controller`` (verified by the
    unit tests): it reuses the pure core helpers ``extract_obstacles`` /
    ``plan_corridor_arcs`` and the side-effect free
    ``ControllerCore._find_sheep_clusters`` to mirror what the controller
    computed this frame, and reads its internal bookkeeping attributes.

    ``robot_pts``: robot-frame lidar points (needed for obstacle/sheep/
    ground-support displays). ``arc``: optional precomputed
    ``(curvatures, free, scores)`` from :func:`core.plan_corridor_arcs`;
    when None it is recomputed here (deterministic, debug-only cost).
    """
    # core.py lives next to this module (same install prefix / scripts dir).
    try:
        from . import core  # type: ignore
    except ImportError:
        import core  # type: ignore

    p = controller.params
    plane = controller.ground_coeff
    method = "local25d" if ground_cells is not None else (
        "plane" if plane is not None else "none")

    support = None
    obstacles = None
    heights = None
    if robot_pts is not None:
        support = _ground_support_points(
            robot_pts, p.ground_range, p.ground_cell_size)
        obstacles = core.extract_obstacles(
            robot_pts, plane, max_range=p.max_range,
            min_height=p.min_height, max_height=p.max_height)
        if obstacles is not None and obstacles.size:
            # Mirror of the core.extract_obstacles mask, kept so each
            # obstacle (x, y) can be paired with its source return's
            # height-above-ground (same inputs -> same subset, but the
            # mask also yields the heights in one pass; debug only).
            x = robot_pts[:, 0]
            y = robot_pts[:, 1]
            z = robot_pts[:, 2]
            dist = np.hypot(x, y)
            if plane is not None:
                ground_z = (plane[0] * x + plane[1] * y + plane[2])
            else:
                ground_z = np.zeros_like(z)
            height = z - ground_z
            mask = (
                (dist >= 0.25)
                & (dist <= p.max_range)
                & (height >= p.min_height)
                & (height <= p.max_height)
            )
            heights = height[mask]
    clusters = []
    if robot_pts is not None:
        try:
            clusters = list(controller._find_sheep_clusters(
                robot_pts, plane))
        except Exception:
            clusters = []

    curv = free = scores = None
    best_idx = None
    if obstacles is not None and obstacles.size:
        if arc is not None:
            curv, free, scores = arc
        else:
            curv, free, scores = core.plan_corridor_arcs(obstacles, p)
        if scores is not None and scores.size:
            best_idx = int(np.argmax(scores))

    state, text = recovery_state_text(controller, stamp)

    waiting = bool(getattr(controller, "_sheep_waiting", False))
    waited = 0.0
    if waiting and getattr(controller, "_sheep_wait_start", None) is not None:
        waited = max(0.0, stamp - controller._sheep_wait_start)
    cooldown = max(
        0.0, float(getattr(controller, "_sheep_cooldown_until", 0.0) - stamp))

    if pose_trail is None:
        # Odometry-only pose history kept by the core (t, yaw, x, y) tuples.
        hist = getattr(controller, "_yaw_hist", None) or []
        if len(hist) >= 2:
            pose_trail = np.array(
                [[h[2], h[3], h[1]] for h in hist[-256:]], dtype=np.float64)

    if command is None:
        command = tuple(controller.last_command)  # type: ignore[attr-defined]

    return DebugSnapshot(
        stamp=stamp,
        ground_method=method,
        ground_plane=(np.asarray(plane, dtype=np.float64)
                      if plane is not None else None),
        ground_cells=(np.asarray(ground_cells, dtype=np.float64)
                      if ground_cells is not None else None),
        ground_support_xy=(support if support is not None
                          else (np.empty((0, 2)) if robot_pts is not None
                                else None)),
        ground_streak=int(getattr(controller, "good_ground_streak", 0)),
        obstacle_xy=obstacles,
        obstacle_height=heights,
        sheep_clusters=clusters,
        sheep_waiting=waiting,
        sheep_waited_s=float(waited),
        sheep_noticed=int(getattr(controller, "_sheep_noticed", 0)),
        sheep_cooldown_s=float(cooldown),
        arc_curvatures=curv,
        arc_free=free,
        arc_scores=scores,
        arc_best_idx=best_idx,
        recovery_state=state,
        recovery_text=text,
        local_map=local_map,
        pose_trail=pose_trail,
        corridor=corridor,
        mppi=mppi,
        stalks=stalks,
        command=tuple(float(c) for c in command),
        pose_odom=(np.asarray(pose_odom, dtype=np.float64).reshape(3)
                   if pose_odom is not None else None),
    )


# ---------------------------------------------------------------------------
# The viz converter
# ---------------------------------------------------------------------------

def _yaw_q(yaw: float) -> list[float]:
    return [math.sin(yaw / 2.0), 0.0, 0.0, math.cos(yaw / 2.0)]


class DebugViz:
    """Convert :class:`DebugSnapshot` frames into debug topic specs.

    ``enabled=False`` (scored runs) makes :meth:`publish` a no-op that
    returns ``[]``: no specs, no topics, no per-frame computation beyond
    the early return.
    """

    def __init__(self, enabled: bool = True,
                 frame: str = "base_link", odom_frame: str = "odom"):
        self.enabled = bool(enabled)
        self.frame = frame
        self.odom_frame = odom_frame
        self._cleared: set[str] = set()
        self._live: dict[str, set[int]] = {}

    # -- lifecycle ----------------------------------------------------------
    def reset(self) -> None:
        """Forget marker ids; next emission re-sends DELETEALL."""
        self._cleared.clear()
        self._live.clear()

    def _emit_markers(self, name: str, markers: list[dict],
                      out: list[TopicMessage]) -> None:
        markers = [m for m in (markers or []) if m is not None]
        if not self.enabled:
            self._live[name] = set()
            return
        if name not in self._cleared:
            m = {
                "action": 3,  # DELETEALL
                "ns": name,
                "id": 0,
                "type": "SPHERE",
                "pose": [0.0, 0.0, 0.0],
                "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.0, 0.0, 0.0],
                "color": [0.0, 0.0, 0.0, 0.0],
                "text": "",
            }
            out.append(TopicMessage(
                topic=TOPICS[name], msg_type="MarkerArray",
                frame=self.frame, payload={"markers": [m]}))
            self._cleared.add(name)
            self._live[name] = set()
            if not markers:
                return
        else:
            old = self._live.get(name, set())
            keep = {m["id"] for m in markers}
            retired = sorted(old - keep)
            if retired:
                dels = []
                for rid in retired:
                    dels.append({
                        "action": 2,  # DELETE
                        "ns": name,
                        "id": int(rid),
                        "type": "SPHERE",
                        "pose": [0.0, 0.0, 0.0],
                        "pose_quat": [0.0, 0.0, 0.0, 1.0],
                        "scale": [0.0, 0.0, 0.0],
                        "color": [0.0, 0.0, 0.0, 0.0],
                        "text": "",
                    })
                out.append(TopicMessage(
                    topic=TOPICS[name], msg_type="MarkerArray",
                    frame=self.frame, payload={"markers": dels}))
            if not markers:
                self._live[name] = set()
                return
        adds = []
        for m in markers:
            am = dict(m)
            am["action"] = 0  # ADD
            adds.append(am)
        out.append(TopicMessage(
            topic=TOPICS[name], msg_type="MarkerArray",
            frame=self.frame, payload={"markers": adds}))
        self._live[name] = {m["id"] for m in markers}

    def _emit_simple(self, name: str, frame: str, payload: dict,
                     out: list[TopicMessage]) -> None:
        if payload is None:
            return
        out.append(TopicMessage(
            topic=TOPICS[name], msg_type=MSG_TYPES[name],
            frame=frame, payload=payload))

    # -- per-frame entry point ---------------------------------------------
    def publish(self, snap: DebugSnapshot) -> list[TopicMessage]:
        if not self.enabled:
            return []
        out: list[TopicMessage] = []
        self._emit_markers("ground_method", self._ground_method(snap), out)
        self._emit_markers("sheep", self._sheep(snap), out)
        self._emit_markers("arcs", self._arcs(snap), out)
        self._emit_markers("recovery", self._recovery(snap), out)
        self._emit_markers("corridor_info", self._corridor_info(snap), out)
        self._emit_markers("mppi", self._mppi(snap), out)
        self._emit_markers("stalks", self._stalks(snap), out)
        self._emit_simple(
            "ground_tiles", self.frame, self._ground_tiles(snap), out)
        self._emit_simple(
            "ground_points", self.frame, self._ground_points(snap), out)
        self._emit_simple(
            "obstacle_points", self.frame, self._obstacle_points(snap), out)
        self._emit_simple(
            "local_map", self.odom_frame, self._local_map(snap), out)
        self._emit_simple(
            "pose_trail", self.odom_frame, self._pose_trail(snap), out)
        self._emit_simple(
            "corridor", self.frame, self._corridor(snap), out)
        # Let the ROS binding stamp markers with the capture/sim time.
        for t in out:
            if t.msg_type == "MarkerArray":
                t.payload["stamp"] = float(snap.stamp)
        return out

    # -- builders ------------------------------------------------------------
    def _ground_tiles(self, snap: DebugSnapshot) -> Optional[dict]:
        if snap.ground_method == "none":
            return None
        xs = np.arange(TILE_X0, TILE_X1 + 1e-9, TILE_STEP)
        ys = np.arange(TILE_Y0, TILE_Y1 + 1e-9, TILE_STEP)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack((gx.ravel(), gy.ravel()))
        if snap.ground_method == "plane" and snap.ground_plane is not None:
            a, b, c = (float(v) for v in snap.ground_plane)
            z = a * pts[:, 0] + b * pts[:, 1] + c
            slope = np.full(pts.shape[0], math.hypot(a, b))
        elif snap.ground_method == "local25d" and snap.ground_cells is not None:
            cells = snap.ground_cells
            # Nearest-cell z per tile; slope from same-cell z variation
            # (cells usually arrive as one point per grid cell).
            key = (np.round(cells[:, 0] / TILE_STEP) * 100000
                   + np.round(cells[:, 1] / TILE_STEP).astype(np.int64)
                   + 50000).astype(np.int64)
            zmap: dict[int, list] = {}
            for i in range(cells.shape[0]):
                zmap.setdefault(int(key[i]), []).append(i)
            order = np.argsort(np.abs(cells[:, 2] - np.median(cells[:, 2])))
            tkey = (np.round(pts[:, 0] / TILE_STEP) * 100000
                    + np.round(pts[:, 1] / TILE_STEP).astype(np.int64)
                    + 50000).astype(np.int64)
            # Prefer cells with the most z variation (real relief) per key.
            ranked: dict[int, int] = {}
            for i in order:
                k = int(key[i])
                if k not in ranked:
                    ranked[k] = int(i)
            idx = np.array([ranked.get(int(k), -1) for k in tkey])
            valid = idx >= 0
            z = np.where(valid, cells[np.clip(idx, 0, cells.shape[0] - 1), 2],
                          0.0)
            slope = np.zeros(pts.shape[0])
            var: dict[int, float] = {}
            for k, lst in zmap.items():
                if len(lst) >= 2:
                    kk = np.array(lst)
                    var[k] = abs(float(np.ptp(cells[kk, 2])))
            for i in np.flatnonzero(valid):
                slope[i] = var.get(int(tkey[i]), 0.0)
        else:
            return None
        colors = np.array(
            [slope_color(s) for s in np.clip(slope, 0.0, TILE_MAX_SLOPE)],
            dtype=np.float64)
        return {
            "frame": self.frame,
            **pack_pointcloud2(np.column_stack((pts, z)), intensity=slope),
            "colors": colors,  # per-point RGBA (0..1), display-level
        }

    def _ground_points(self, snap: DebugSnapshot) -> Optional[dict]:
        if snap.ground_support_xy is None:
            return None
        xy = snap.ground_support_xy
        if xy is not None and xy.size:
            pts = np.column_stack((xy[:, 0], xy[:, 1], np.zeros(xy.shape[0])))
            return {
                "frame": self.frame,
                **pack_pointcloud2(pts),
                "color": COLORS["ground_points"],
            }
        return None

    def _obstacle_points(self, snap: DebugSnapshot) -> Optional[dict]:
        if snap.obstacle_xy is None:
            return None
        xy = snap.obstacle_xy
        if xy.size == 0:
            return None
        z = np.zeros(xy.shape[0])
        if snap.obstacle_height is not None:
            z = np.clip(snap.obstacle_height, 0.05, 3.0)
        pts = np.column_stack((xy[:, 0], xy[:, 1], z))
        return {
            "frame": self.frame,
            **pack_pointcloud2(pts, intensity=snap.obstacle_height),
            "color": COLORS["obstacle_points"],
        }

    def _ground_method(self, snap: DebugSnapshot) -> list[dict]:
        if snap.ground_method == "plane" and snap.ground_plane is not None:
            a, b, c = (float(v) for v in snap.ground_plane)
            text = "ground: PLANE z=%.3f %+.3fx %+.3fy | streak %d/10" % (
                c, a, b, snap.ground_streak)
        elif snap.ground_method == "local25d":
            text = "ground: LOCAL 2.5D | %d cells" % int(
                0 if snap.ground_cells is None else snap.ground_cells.shape[0])
        else:
            text = "ground: NO MODEL (streak %d/10)" % snap.ground_streak
        col = (COLORS["ground_points"]
               if snap.ground_method != "none" else (1.0, 0.4, 0.4, 1.0))
        return [{
            "action": 0, "ns": "ground_method", "id": 0,
            "type": "TEXT_VIEW_FRAMED",
            "pose": [-0.2, 0.0, 0.55], "pose_quat": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.16, 0.34, 1.0], "color": col, "text": text,
        }]

    def _sheep(self, snap: DebugSnapshot) -> list[dict]:
        markers: list[dict] = []
        for i, c in enumerate(snap.sheep_clusters):
            markers.append({
                "action": 0, "ns": "sheep", "id": i + 1,
                "type": "CUBE",
                "pose": [float(c["cx"]), float(c["cy"]), 0.75],
                "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [max(0.15, float(c["xspan"]) + 0.2),
                           max(0.15, float(c["yspan"]) + 0.2), 0.6],
                "color": status_color("waiting" if snap.sheep_waiting else "ok"),
                "text": "",
            })
        if snap.sheep_waiting:
            text = ("SHEEP WAITING %.1f s | blocking | noticed=%d | "
                    "cooldown %.1f s"
                    % (snap.sheep_waited_s, snap.sheep_noticed,
                       snap.sheep_cooldown_s))
        else:
            text = ("sheep: clear | noticed=%d | cooldown %.1f s"
                     % (snap.sheep_noticed, snap.sheep_cooldown_s))
        markers.append({
            "action": 0, "ns": "sheep", "id": 900,
            "type": "TEXT_VIEW_FRAMED",
            "pose": [0.3, 0.0, 1.05], "pose_quat": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.14, 0.4, 1.0],
            "color": status_color("waiting" if snap.sheep_waiting else "ok"),
            "text": text,
        })
        return markers

    def _arc_arc_points(self, k: float, s0: float, s1: float,
                        step: float) -> np.ndarray:
        """Sample a constant-curvature arc from s0 to s1 (robot frame)."""
        n = max(2, int(math.ceil((s1 - s0) / step)) + 1)
        ss = np.linspace(s0, s1, n)
        if abs(k) < 1e-9:
            return np.column_stack((ss, np.zeros_like(ss)))
        ang = k * ss
        x = np.sin(ang) / k
        y = (1.0 - np.cos(ang)) / k
        return np.column_stack((x, y))

    def _arcs(self, snap: DebugSnapshot) -> list[dict]:
        if (snap.arc_curvatures is None or snap.arc_free is None
                or snap.arc_scores is None or snap.arc_curvatures.size == 0):
            return [{
                "action": 0, "ns": "arcs", "id": 1000,
                "type": "TEXT_VIEW_FRAMED",
                "pose": [0.5, 0.0, 0.9], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.13, 0.34, 1.0], "color": COLORS["text"],
                "text": "arcs: n/a (no obstacles)",
            }]
        curv = snap.arc_curvatures
        free = snap.arc_free
        K = int(curv.shape[0])
        s0, s1, step = 0.5, 10.0, 0.25
        rank = np.argsort(snap.arc_scores)[::-1]
        markers: list[dict] = []
        for pos, i in enumerate(range(K)):
            i = int(i)
            col = rank_color(pos, K)
            points = self._arc_arc_points(float(curv[i]), s0, s1, step)
            markers.append({
                "action": 0, "ns": "arcs", "id": 100 + i,
                "type": "LINE_LIST",
                "pose": [0.0, 0.0, 0.0], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.01, 0.01, 1.0],
                "color": col,
                "line_width": 3.0 if i == snap.arc_best_idx else 1.0,
                "text": "",
                "points": [[float(x), float(y), 0.02]
                           for x, y in points[::2]],
            })
        best = int(snap.arc_best_idx) if snap.arc_best_idx is not None else 0
        ex, ey = (self._arc_arc_points(
            float(curv[best]), s0, s1, step)[-1])
        markers.append({
            "action": 0, "ns": "arcs", "id": 1000,
            "type": "TEXT_VIEW_FRAMED",
            "pose": [float(ex), float(ey), 0.25],
            "pose_quat": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.12, 0.30, 1.0], "color": COLORS["arc_best"],
            "text": "k=%+.3f  free=%.1f m  #%d/%d  v=%.2f" % (
                float(curv[best]), float(free[best]), best + 1, K,
                snap.command[0]),
        })
        return markers

    def _recovery(self, snap: DebugSnapshot) -> list[dict]:
        return [{
            "action": 0, "ns": "recovery", "id": 0,
            "type": "TEXT_VIEW_FRAMED",
            "pose": [0.0, -0.55, 0.45], "pose_quat": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.12, 0.46, 1.0],
            "color": status_color(snap.recovery_state),
            "text": snap.recovery_text or "recovery: idle",
        }]

    def _corridor(self, snap: DebugSnapshot) -> Optional[dict]:
        c = snap.corridor
        if c is None or not getattr(c, "valid", False):
            return None
        pts = np.asarray(getattr(c, "points_xy"), dtype=np.float64)
        if pts.size == 0:
            return None
        q = float(getattr(c, "quality", 0.0))
        conf = float(getattr(c, "confidence", 0.0))
        col = quality_color(min(q, conf))
        return {
            "frame": self.frame,
            "points": [[float(x), float(y), 0.05] for x, y in pts],
            "color": col,
        }

    def _corridor_info(self, snap: DebugSnapshot) -> list[dict]:
        c = snap.corridor
        if c is None:
            return [{
                "action": 0, "ns": "corridor_info", "id": 0,
                "type": "TEXT_VIEW_FRAMED",
                "pose": [0.6, 0.35, 0.8], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.12, 0.30, 1.0], "color": COLORS["text"],
                "text": "corridor: n/a",
            }]
        valid = bool(getattr(c, "valid", False))
        q = float(getattr(c, "quality", 0.0))
        conf = float(getattr(c, "confidence", 0.0))
        hint = getattr(c, "speed_limit_hint", None)
        reason = getattr(c, "reason", None)
        text = "corridor: %s q=%.2f c=%.2f" % (
            "valid" if valid else "INVALID", q, conf)
        if valid and hint is not None:
            text += "  v<=%.1f m/s" % float(hint)
        if reason:
            text += "  (%s)" % str(reason)
        return [{
            "action": 0, "ns": "corridor_info", "id": 0,
            "type": "TEXT_VIEW_FRAMED",
            "pose": [0.6, 0.35, 0.8], "pose_quat": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.12, 0.36, 1.0],
            "color": quality_color(min(q, conf)) if valid else (
                0.95, 0.30, 0.25, 1.0),
            "text": text,
        }]

    def _local_map(self, snap: DebugSnapshot) -> Optional[dict]:
        m = snap.local_map
        if m is None:
            return None
        xy = np.asarray(getattr(m, "xy"), dtype=np.float64)
        if xy.size == 0:
            return None
        res = float(getattr(m, "resolution", 0.1))
        conf = getattr(m, "confidence", None)
        if conf is None:
            conf = np.ones(xy.shape[0], dtype=np.float64)
        conf = np.clip(np.asarray(conf, dtype=np.float64).reshape(-1), 0.0, 1.0)
        pose = snap.pose_odom
        if pose is None:
            # Robot-frame grid (robot at origin, identity rotation).
            pose = np.zeros(3)
        yaw = float(pose[2])
        cy, sy = math.cos(yaw), math.sin(yaw)
        ro = np.array([[cy, -sy], [sy, cy]])
        odom = (ro @ xy.T).T + pose[0:2]
        if conf.shape[0] < odom.shape[0]:
            conf = np.concatenate([
                conf, np.ones(odom.shape[0] - conf.shape[0])])
        x0, x1 = float(odom[:, 0].min()), float(odom[:, 0].max())
        y0, y1 = float(odom[:, 1].min()), float(odom[:, 1].max())
        # Align origin to the resolution grid.
        ox = math.floor(x0 / res) * res
        oy = math.floor(y0 / res) * res
        w = int(min(LOCAL_MAP_MAX_CELLS,
                    max(1, math.ceil((x1 - ox) / res)) + 1))
        h = int(min(LOCAL_MAP_MAX_CELLS,
                    max(1, math.ceil((y1 - oy) / res)) + 1))
        data = [0] * (w * h)
        cx = (odom[:, 0] - ox) / res
        cyg = (odom[:, 1] - oy) / res
        ix = np.floor(cx).astype(np.int64)
        iy = np.floor(cyg).astype(np.int64)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        for j in np.flatnonzero(ok):
            data[iy[j] * w + ix[j]] = int(round(float(conf[j]) * 100.0))
        return {
            "frame": self.odom_frame,
            "origin": [float(ox), float(oy), 0.0],
            "size": [w, h],
            "resolution": res,
            "data": data,
        }

    def _pose_trail(self, snap: DebugSnapshot) -> Optional[dict]:
        trail = snap.pose_trail
        if trail is None or trail.size == 0:
            return None
        pts = np.asarray(trail, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] < 2:
            return None
        return {
            "frame": self.odom_frame,
            "points": [[float(x), float(y), 0.0] for x, y, _z in pts],
            "color": (0.55, 0.75, 1.0, 1.0),
        }

    def _mppi(self, snap: DebugSnapshot) -> list[dict]:
        d = snap.mppi
        if not d:
            return []
        cands = list(d.get("candidates") or [])
        chosen = d.get("chosen", None)
        costs = [float(cost) for _pts, cost in cands]
        cmin, cmax = (min(costs), max(costs)) if costs else (0.0, 1.0)
        span = max(cmax - cmin, 1e-9)
        markers: list[dict] = []
        for i, (pts, cost) in enumerate(cands):
            pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            if pts.size == 0:
                continue
            is_chosen = (chosen == i)
            t = (float(cost) - cmin) / span
            if is_chosen:
                col = (1.0, 0.95, 0.20, 1.0)
            else:
                col = (1.0 - 0.75 * t, 0.90 - 0.70 * t, 0.50 - 0.30 * t,
                       0.90 - 0.50 * t)
            markers.append({
                "action": 0, "ns": "mppi", "id": 200 + i,
                "type": "LINE_LIST",
                "pose": [0.0, 0.0, 0.0], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.01, 0.01, 1.0],
                "color": col,
                "line_width": 3.0 if is_chosen else 1.0,
                "text": "",
                "points": [[float(x), float(y), 0.04] for x, y in pts[::1]],
            })
        if cands:
            text = "MPPI: %d candidates" % len(cands)
            if chosen is not None and 0 <= int(chosen) < len(cands):
                text += "  chosen #%d cost=%.3f" % (
                    int(chosen), float(cands[int(chosen)][1]))
            markers.append({
                "action": 0, "ns": "mppi", "id": 999,
                "type": "TEXT_VIEW_FRAMED",
                "pose": [0.6, -0.35, 0.9], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.12, 0.30, 1.0],
                "color": COLORS["text"], "text": text,
            })
        return markers

    def _stalks(self, snap: DebugSnapshot) -> list[dict]:
        d = snap.stalks
        if not d:
            return []
        markers: list[dict] = []
        pts = d.get("points_xy")
        if pts is not None:
            pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            if pts.size:
                markers.append({
                    "action": 0, "ns": "stalks", "id": 1,
                    "type": "POINTS",
                    "pose": [0.0, 0.0, 0.0], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                    "scale": [0.03, 0.03, 0.03],
                    "color": (0.85, 0.75, 0.35, 1.0), "text": "",
                    "points": [[float(x), float(y), 0.9] for x, y in pts],
                })
        for i, row in enumerate(list(d.get("rows") or [])):
            row = np.asarray(row, dtype=np.float64).reshape(-1, 2)
            if row.size == 0:
                continue
            markers.append({
                "action": 0, "ns": "stalks", "id": 100 + i,
                "type": "LINE_LIST",
                "pose": [0.0, 0.0, 0.0], "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.015, 0.015, 1.0],
                "color": (0.95, 0.85, 0.30, 0.85), "text": "",
                "points": [[float(x), float(y), 0.9] for x, y in row],
            })
        for i, est in enumerate(list(d.get("estimates") or [])[:4]):
            markers.append({
                "action": 0, "ns": "stalks", "id": 500 + i,
                "type": "TEXT_VIEW_FRAMED",
                "pose": [0.4, 0.45 + 0.18 * i, 1.0],
                "pose_quat": [0.0, 0.0, 0.0, 1.0],
                "scale": [0.10, 0.36, 1.0], "color": COLORS["text"],
                "text": str(est),
            })
        return markers
