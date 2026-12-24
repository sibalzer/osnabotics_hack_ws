#!/usr/bin/env python3
"""Leaf-release stillstand resolution for border-plant foliage (Plan A).

Offline module for the ACORN maize racer (SWE-Plan A, base 0190a6a; see
``test/plans/stillstand_leaf_release.md``). When the corridor planner is
stalled by attached low maize leaves (free 0.4-0.95 m -> ``v=0`` while
``best_free <= stop_distance``), the supervisor issues a bounded, staged
release: after 2-3 s of stillstand (no sheep wait, no active
escape/reverse, pose available, leaf points near, hard-only free >
``stop_distance``) the robot charges slowly (<= 0.5 m/s) along the
existing row-centre curvature, checking progress against odometry, a
time limit, and the hard obstacle set (stems/bales/sheep/human/static
stay hard; leaves are the only soft class). On failure it retreats via
the existing bounded reverse/escape policy and latches until the robot
has made real progress or the hard free space opens again.

Interface (name-binding per plan section 2):

* label constants ``LABEL_GROUND``..``LABEL_UNKNOWN`` and
  ``SEMANTIC_LABELS``; per point ``labels`` + ``confidence`` in [0, 1].
* :func:`classify_obstacles` -> :class:`LeafClassification`; the narrow
  geometric fallback (height above local ground, 2-D cell clustering,
  shape, attachment) is active without a semantic backend and produces
  the same schema; a later semantic module only supplies
  ``labels``/``confidence`` through the same adapter (fail-closed: only
  ``maize_leaf`` with ``confidence >= leaf_min_confidence`` is soft).
* :class:`LeafReleaseSupervisor` with ``reset()`` and
  ``update(now, planner_command, baseline_free, obstacles,
  hard_obstacles, leaf_obstacles, pose_xy, path_distance,
  sheep_waiting, sheep_trigger, escape_active, reverse_active,
  params) -> LeafReleaseDecision(active, command, state, retreat,
  debug)``; states ``off``/``charge``/``release``/``retreat``
  (``failed-latch``). The injected ``plan`` callable has the contract
  ``plan(obstacles, leaf_points_or_None) -> (best_kappa, best_free)``
  (hard-only when ``leaf_points_or_None`` is ``None``); it is supplied
  by ``core.py`` and this module never imports ``core``/``behavior``/ROS.

Calibration provenance (no sim/generator values): the fixture band
free 0.4-0.95 m and the leaf geometry (low thin sheets, vertical span
<= 0.25 m, attached to stem rows) come from the cc985f0 B diagnostics
(72 base runs, 28 runs > 40 s stillstand) and the offline fixture
scenes of ``test/test_leaf_release.py``. Delay 2.0-3.0 s and speed
<= 0.5 m/s are the order (Auftrag) bounds; the validator enforces them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Labels compatible with the semantic colleague module (plan section 2).
LABEL_GROUND = 0
LABEL_MAIZE_STEM = 1
LABEL_MAIZE_LEAF = 2
LABEL_SHEEP = 3
LABEL_HUMAN = 4
LABEL_HAY_BALE = 5
LABEL_STATIC = 6
LABEL_UNKNOWN = 7

SEMANTIC_LABELS = {
    LABEL_GROUND: "ground",
    LABEL_MAIZE_STEM: "maize_stem",
    LABEL_MAIZE_LEAF: "maize_leaf",
    LABEL_SHEEP: "sheep",
    LABEL_HUMAN: "human",
    LABEL_HAY_BALE: "hay_bale",
    LABEL_STATIC: "static",
    LABEL_UNKNOWN: "unknown",
}

# Near window (robot frame, m) for ``near_leaf_count``: leaves that can
# plausibly stall the corridor in front of the robot.
_NEAR_X_MIN = -0.5
_NEAR_X_MAX = 2.0
_NEAR_Y_LIM = 2.5


@dataclass(frozen=True)
class LeafReleaseConfig:
    """Overridable tuning for the leaf release (test/calibration values).

    Not a ``ControllerParams`` field (characterization structure gate):
    the flag and config are constructor-only, mirroring the
    ``safety_gate_enable`` precedent (commit 0765a18).
    """

    # Order (Auftrag) bounds: 2-3 s stillstand before any forward command.
    release_delay_s: float = 2.5
    # Order speed cap during release.
    release_speed_mps: float = 0.5
    # Time limit of one release episode.
    max_release_s: float = 4.0
    # Odometry progress check window and required chord.
    progress_window_s: float = 1.0
    min_progress_m: float = 0.20
    # Cooldown before re-arming (mirrors ControllerParams.recovery_cooldown).
    recovery_cooldown_s: float = 0.5
    # Soft planner leaf cost: leaf_cost_weight * leaf_hit_fraction is
    # subtracted from the arc score (kept < plan_curvature_penalty).
    leaf_cost_weight: float = 0.10
    # 2-D clustering cell for the geometric classifier.
    leaf_cell_m: float = 0.20
    # Height band (above local ground) in which a sheet counts as a leaf.
    leaf_max_height_m: float = 1.0
    # A leaf sheet is thin (vertical span) and low (minimum height).
    leaf_max_vertical_span_m: float = 0.25
    leaf_min_height_m: float = 0.10
    # Stems: tall thin columns.
    stem_min_vertical_span_m: float = 0.60
    stem_max_footprint_m: float = 0.30
    # Attachment: a stem column must lie this close (lateral, m).
    cluster_neighbor_m: float = 0.25
    # Minimum per-point confidence for a semantic maize_leaf to be soft.
    leaf_min_confidence: float = 0.70

    def __post_init__(self) -> None:
        if not (2.0 <= self.release_delay_s <= 3.0):
            raise ValueError(
                "release_delay_s must stay within 2.0-3.0 s "
                f"(got {self.release_delay_s})")
        if not (0.0 < self.release_speed_mps <= 0.5):
            raise ValueError(
                "release_speed_mps must be in (0, 0.5] "
                f"(got {self.release_speed_mps})")
        for name in ("max_release_s", "progress_window_s", "min_progress_m",
                     "recovery_cooldown_s", "leaf_cost_weight", "leaf_cell_m",
                     "leaf_max_height_m", "leaf_max_vertical_span_m",
                     "leaf_min_height_m", "stem_min_vertical_span_m",
                     "stem_max_footprint_m", "cluster_neighbor_m"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not (0.0 <= self.leaf_min_confidence <= 1.0):
            raise ValueError("leaf_min_confidence must be in [0, 1]")
        if not (self.leaf_min_height_m <= self.leaf_max_height_m):
            raise ValueError("leaf_min_height_m must be <= leaf_max_height_m")


@dataclass(frozen=True)
class LeafClassification:
    """Result of :func:`classify_obstacles` (one entry per obstacle point)."""

    label_codes: np.ndarray  # int64 per point (LABEL_*)
    confidence: np.ndarray  # float64 per point in [0, 1]
    leaf_mask: np.ndarray  # bool per point: soft (passable) points
    hard_mask: np.ndarray  # bool per point: hard (blocking) points
    leaf_count: int
    hard_count: int
    near_leaf_count: int
    source: str  # "geometric" or "semantic"

    @property
    def leaf(self) -> np.ndarray:
        return self.leaf_mask


def _near_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ((x >= _NEAR_X_MIN) & (x <= _NEAR_X_MAX)
            & (np.abs(y) <= _NEAR_Y_LIM))


def _cluster_cells(
    x: np.ndarray, y: np.ndarray, cell: float
) -> list[np.ndarray]:
    """Connected components over occupied grid cells (8-neighbour)."""
    ix = np.floor(x / cell).astype(np.int64)
    iy = np.floor(y / cell).astype(np.int64)
    keys = ix * 100000 + (iy + 50000)
    cells: dict[int, list[int]] = {}
    for i in range(len(x)):
        cells.setdefault(int(keys[i]), []).append(i)
    clusters: list[np.ndarray] = []
    seen: set[int] = set()
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[int] = []
        while stack:
            key = stack.pop()
            comp.append(key)
            cx, cy = divmod(key, 100000)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nk = (cx + dx) * 100000 + (cy + dy)
                    if nk in cells and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        clusters.append(np.array(
            [i for k in comp for i in cells[k]], dtype=np.int64))
    return clusters


def _box_x_gap(ax0, ax1, bx0, bx1) -> float:
    return max(0.0, max(ax0, bx0) - min(ax1, bx1))


def _box_y_dist(ay0, ay1, by) -> float:
    if ay0 <= by <= ay1:
        return 0.0
    return min(abs(by - ay0), abs(by - ay1))


def classify_obstacles(
    obstacles: np.ndarray,
    heights: np.ndarray,
    params: "object",  # ControllerParams (duck-typed, no import)
    config: LeafReleaseConfig | None = None,
    *,
    semantic_labels: np.ndarray | None = None,
    semantic_confidence: np.ndarray | None = None,
) -> LeafClassification:
    """Split obstacle points into soft leaves and hard everything else.

    ``obstacles`` are (x, y) robot-frame points as produced by
    ``core.extract_obstacles``; ``heights`` is the height *above the
    local ground model* per point (never absolute z). Only attached
    low thin sheets become ``maize_leaf`` (soft); stems, bales, sheep,
    humans, static clutter, single points, and anything uncertain stay
    hard (fail-closed).
    """
    cfg = config or LeafReleaseConfig()
    if obstacles is None or obstacles.size == 0:
        empty = np.zeros((0, 2), dtype=float)
        z = np.zeros(0, dtype=np.int64)
        f = np.zeros(0, dtype=np.float64)
        return LeafClassification(
            label_codes=z, confidence=f, leaf_mask=np.zeros(0, bool),
            hard_mask=np.zeros(0, bool), leaf_count=0, hard_count=0,
            near_leaf_count=0,
            source="semantic" if semantic_labels is not None
            else "geometric")
    obs = np.asarray(obstacles, dtype=float)
    n = obs.shape[0]
    h = np.asarray(heights, dtype=float).ravel()
    if h.size != n:
        raise ValueError("heights must match obstacles row count")
    x, y = obs[:, 0], obs[:, 1]

    labels = np.full(n, LABEL_UNKNOWN, dtype=np.int64)
    conf = np.ones(n, dtype=np.float64)
    leaf_part: list[np.ndarray] = []
    stem_part: list[np.ndarray] = []
    clusters = _cluster_cells(x, y, cfg.leaf_cell_m)
    stem_boxes: list[tuple[float, float, float, float]] = []
    # Pass 1: find stem columns (tall, thin) inside clusters.
    for idx in clusters:
        cx, cy, ch = x[idx], y[idx], h[idx]
        xspan = float(cx.max() - cx.min())
        yspan = float(cy.max() - cy.min())
        vspan = float(ch.max() - ch.min())
        if (idx.size >= 3 and xspan <= cfg.stem_max_footprint_m
                and yspan <= cfg.stem_max_footprint_m
                and vspan >= cfg.stem_min_vertical_span_m):
            labels[idx] = LABEL_MAIZE_STEM
            stem_part.append(idx)
            stem_boxes.append((float(cx.min()), float(cx.max()),
                               float(cy.min()), float(cy.max())))
    # Pass 2: low thin sheets attached to a stem column (same cluster or
    # a neighbouring stem box) become leaves; everything else stays hard.
    # A cluster can be mixed (stem column points merged with the attached
    # sheet, as when leaves touch the stem in a real point cloud): the
    # low part is then checked as a sheet against a stem-like column
    # inside the cluster's own tall part.
    stem_idx = (np.concatenate(stem_part)
                if stem_part else np.zeros(0, np.int64))
    for idx in clusters:
        if idx.size < 3:
            continue
        cx, cy, ch = x[idx], y[idx], h[idx]
        tall = ch > cfg.leaf_max_height_m
        if np.any(tall):
            # Mixed cluster: the low part is the sheet candidate; the
            # low points of the stem columns (sharing a 2-D cell with a
            # tall point) stay hard, and the remaining low points must
            # form a low thin sheet next to a stem-like column.
            lix, tix = idx[~tall], idx[tall]
            if lix.size < 3:
                continue
            tall_cells = {(int(np.floor(x[i] / cfg.leaf_cell_m)),
                           int(np.floor(y[i] / cfg.leaf_cell_m)))
                          for i in tix}
            cand = [i for i in lix
                     if (int(np.floor(x[i] / cfg.leaf_cell_m)),
                         int(np.floor(y[i] / cfg.leaf_cell_m)))
                     not in tall_cells]
            if len(cand) < 3:
                continue
            stem_like = False
            tx, ty, th = x[tix], y[tix], h[tix]
            for cc in _cluster_cells(tx, ty, cfg.leaf_cell_m):
                if (cc.size >= 3
                        and float(tx[cc].max() - tx[cc].min())
                        <= cfg.stem_max_footprint_m
                        and float(ty[cc].max() - ty[cc].min())
                        <= cfg.stem_max_footprint_m
                        and float(th[cc].max() - th[cc].min())
                        >= cfg.stem_min_vertical_span_m):
                    stem_like = True
                    break
            if not stem_like:
                continue
            cand = np.array(cand, dtype=np.int64)
            sx, sy, sh = x[cand], y[cand], h[cand]
            if (float(sh.min()) >= cfg.leaf_min_height_m
                    and float(sh.max()) <= cfg.leaf_max_height_m
                    and float(sh.max() - sh.min())
                    <= cfg.leaf_max_vertical_span_m
                    and float(sx.max() - sx.min())
                    <= 2.0 * cfg.leaf_cell_m * 3):
                labels[cand] = LABEL_MAIZE_LEAF
                leaf_part.append(cand)
            continue
        if np.any(np.isin(idx, stem_idx)):
            continue
        xspan = float(cx.max() - cx.min())
        vspan = float(ch.max() - ch.min())
        attached = False
        for (sx0, sx1, sy0, sy1) in stem_boxes:
            if (_box_x_gap(float(cx.min()), float(cx.max()),
                            sx0, sx1) <= 2.0 * cfg.cluster_neighbor_m
                    and min(_box_y_dist(sy0, sy1, float(cy.min())),
                            _box_y_dist(sy0, sy1, float(cy.max())))
                    <= cfg.cluster_neighbor_m):
                attached = True
                break
        if (float(ch.min()) >= cfg.leaf_min_height_m
                and float(ch.max()) <= cfg.leaf_max_height_m
                and vspan <= cfg.leaf_max_vertical_span_m
                and xspan <= 2.0 * cfg.leaf_cell_m * 3
                and attached):
            labels[idx] = LABEL_MAIZE_LEAF
            leaf_part.append(idx)
    leaf_mask = np.zeros(n, dtype=bool)
    for idx in leaf_part:
        leaf_mask[idx] = True
    # Semantic adapter: only a confident maize_leaf may be soft; every
    # other label (sheep/human/bale/static/unknown) forces hard.
    if semantic_labels is not None:
        sl = np.asarray(semantic_labels, dtype=np.int64).ravel()
        sc = (np.ones(n, dtype=np.float64)
              if semantic_confidence is None
              else np.asarray(semantic_confidence, dtype=float).ravel())
        if sl.size != n or sc.size != n:
            raise ValueError("semantic labels/confidence must match rows")
        eligible = (sl == LABEL_MAIZE_LEAF) & (sc >= cfg.leaf_min_confidence)
        leaf_mask = leaf_mask & eligible
        labels = np.where(leaf_mask, LABEL_MAIZE_LEAF, sl)
        conf = np.clip(sc, 0.0, 1.0)

    hard_mask = ~leaf_mask
    near = _near_mask(x, y)
    return LeafClassification(
        label_codes=labels,
        confidence=conf,
        leaf_mask=leaf_mask,
        hard_mask=hard_mask,
        leaf_count=int(leaf_mask.sum()),
        hard_count=int(hard_mask.sum()),
        near_leaf_count=int((leaf_mask & near).sum()),
        source="semantic" if semantic_labels is not None else "geometric")


@dataclass(frozen=True)
class LeafReleaseDecision:
    """One supervisor output; ``command`` is the (v, w) override."""

    active: bool
    command: tuple[float, float]
    state: str  # off | charge | release | retreat | failed-latch
    retreat: bool  # True exactly on the retreat transition frame
    debug: dict = field(default_factory=dict)


class LeafReleaseSupervisor:
    """Staged leaf-release state machine (see module docstring).

    ``plan`` implements the contract
    ``plan(obstacles, leaf_points_or_None) -> (best_kappa, best_free)``;
    ``leaf_points_or_None=None`` must evaluate the hard-only corridor
    (all points blocking).
    """

    def __init__(
        self,
        config: LeafReleaseConfig | None = None,
        plan=None,
    ):
        self.config = config or LeafReleaseConfig()
        self._plan = plan
        self._state = "off"
        self._zero_since: float | None = None
        self._release_start: float | None = None
        self._start_pose: tuple[float, float] | None = None
        self._latch_pose: tuple[float, float] | None = None
        self._cooldown_until = 0.0
        self._last_reason = 0
        self._leaf_n = 0
        self._hard_n = 0
        self._lrf = 0.0
        self.reset()

    # -- state handling -------------------------------------------------
    def reset(self) -> None:
        self._state = "off"
        self._zero_since = None
        self._release_start = None
        self._start_pose = None
        self._latch_pose = None
        self._cooldown_until = 0.0
        self._last_reason = 0

    def park(self) -> None:
        """Abort an in-flight episode without touching the failed latch.

        Called by the behaviour layer on stall-gate-off frames (the
        planner drives again, or no obstacles): a charge that froze
        mid-delay would otherwise keep its timer and enter the release
        immediately on the next stall, bypassing the 2-3 s delay. The
        failed latch survives: it is pose-relative (re-arm checks the
        odometry chord against the latch pose), so driving away and
        stalling again re-arms legitimately.
        """
        if self._state in ("charge", "release"):
            self._state = "off"
            self._zero_since = None
            self._release_start = None
            self._start_pose = None

    def _chord(self, pose) -> float:
        if self._start_pose is None or pose is None:
            return 0.0
        return math.hypot(pose[0] - self._start_pose[0],
                          pose[1] - self._start_pose[1])

    def _charge_elapsed(self, now: float) -> float:
        if self._zero_since is None:
            return 0.0
        return now - self._zero_since

    def _release_elapsed(self, now: float) -> float:
        if self._release_start is None:
            return 0.0
        return now - self._release_start

    def _enter_release(self, now: float, pose) -> None:
        self._state = "release"
        self._release_start = now
        self._start_pose = (float(pose[0]), float(pose[1]))

    def _retreat(self, now: float, reason: int, pose) -> None:
        self._state = "failed-latch"
        self._release_start = None
        if pose is not None:
            self._latch_pose = (float(pose[0]), float(pose[1]))
        self._cooldown_until = now + self.config.recovery_cooldown_s
        self._last_reason = reason

    # -- helpers ---------------------------------------------------------
    def _hard_free(self, obstacles) -> float:
        if self._plan is None:
            return 0.0
        try:
            _kappa, free = self._plan(obstacles, None)
        except Exception:  # noqa: BLE001 - planner hiccups stay fail-closed
            return 0.0
        return float(free)

    def _debug(self, code: int, now: float, pose, retreat: bool) -> dict:
        cfg = self.config
        if self._state == "release":
            lrt = self._release_elapsed(now)
            lrp = self._chord(pose)
        elif self._state == "charge":
            lrt = self._charge_elapsed(now)
            lrp = 0.0
        else:
            lrt = 0.0
            lrp = self._chord(pose)
        return {
            "lr": code,
            "lrn": int(self._leaf_n),
            "lrs": int(self._hard_n),
            "lrf": round(self._lrf, 2),
            "lrt": round(lrt, 2),
            "lrp": round(lrp, 2),
            "lrr": int(self._last_reason),
        }

    # -- main entry point ------------------------------------------------
    def update(
        self,
        now: float,
        planner_command: tuple[float, float],
        baseline_free: float,
        obstacles: np.ndarray,
        hard_obstacles: np.ndarray,
        leaf_obstacles: np.ndarray,
        pose_xy: tuple[float, float] | None,
        path_distance: float,
        sheep_waiting: bool,
        sheep_trigger: int,
        escape_active: bool,
        reverse_active: bool,
        params: "object",  # ControllerParams (duck-typed)
    ) -> LeafReleaseDecision:
        cfg = self.config
        st = self._state
        p = planner_command
        v_cmd = float(p[0]) if p is not None else 0.0
        n_leaf = 0 if leaf_obstacles is None else int(leaf_obstacles.shape[0])
        n_hard = 0 if hard_obstacles is None else int(hard_obstacles.shape[0])
        self._leaf_n, self._hard_n = n_leaf, n_hard
        self._lrf = self._hard_free(obstacles)
        lrf = self._lrf
        near = int(np.count_nonzero(_near_mask(
            leaf_obstacles[:, 0], leaf_obstacles[:, 1]))
            if n_leaf else 0)
        stopped = v_cmd <= float(params.recovery_zero_speed)
        blocked_free = float(baseline_free) <= float(params.stop_distance)

        # Priority 1: sheep (wait or fresh trigger).
        if sheep_waiting or int(sheep_trigger) > 0:
            if st in ("charge", "release"):
                self._retreat(now, 1, pose_xy)
                self._state = "off"
                self._zero_since = None
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "off", False,
                    self._debug(0, now, pose_xy, False))
            return LeafReleaseDecision(
                False, (0.0, 0.0), "off", False,
                self._debug(0, now, pose_xy, False))

        # Priority 2: active escape/reverse owns the command.
        if escape_active or reverse_active:
            if st in ("charge", "release"):
                self._state = "off"
                self._zero_since = None
            return LeafReleaseDecision(
                False, (0.0, 0.0), "off", False,
                self._debug(0, now, pose_xy, False))

        # Missing pose: charge cannot start, an in-flight release aborts.
        if pose_xy is None:
            if st == "release":
                self._retreat(now, 2, None)
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "failed-latch", True,
                    self._debug(3, now, None, True))
            if st == "charge":
                self._state = "off"
                self._zero_since = None
            return LeafReleaseDecision(
                False, (0.0, 0.0), "off", False,
                self._debug(0, now, None, False))

        # Failed latch: re-arm only after the cooldown and on real
        # progress or an open base corridor (never immediately, and
        # never on the hard-only planner free, which can stay open
        # while the drivable corridor is still blocked -> that would
        # re-arm on the same pose).
        if st == "failed-latch":
            rearm = False
            if self._latch_pose is not None and now >= self._cooldown_until:
                d = math.hypot(pose_xy[0] - self._latch_pose[0],
                               pose_xy[1] - self._latch_pose[1])
                rearm = (d >= cfg.min_progress_m
                         or float(baseline_free)
                         > float(params.stop_distance))
            if rearm:
                self._state = "off"
                self._zero_since = None
                self._latch_pose = None
            else:
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "failed-latch", False,
                    self._debug(3, now, pose_xy, False))

        if st == "charge":
            # The hold/reverse machinery may run in parallel; the timer
            # counts non-sheep zero frames only (gate re-checked).
            if not (stopped and near > 0 and lrf > float(params.stop_distance)
                     and blocked_free and now >= self._cooldown_until):
                self._state = "off"
                self._zero_since = None
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "off", False,
                    self._debug(0, now, pose_xy, False))
            if self._charge_elapsed(now) >= cfg.release_delay_s:
                self._enter_release(now, pose_xy)
                # The entry frame still issues no forward command; keep
                # the charge code so lr==2 stays the exact mark of an
                # active release (the marker flags the transition).
                dbg = self._debug(1, now, pose_xy, False)
                dbg["_lr_entered"] = 1
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "release", False, dbg)
            return LeafReleaseDecision(
                False, (0.0, 0.0), "charge", False,
                self._debug(1, now, pose_xy, False))

        if st == "release":
            # Fresh classification arrives every frame via the masks.
            if lrf <= float(params.stop_distance):
                self._retreat(now, 2, pose_xy)
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "failed-latch", True,
                    self._debug(3, now, pose_xy, True))
            if float(baseline_free) > float(params.stop_distance):
                # Staged handover: the corridor is hard-open again.
                self._state = "off"
                self._zero_since = None
                self._release_start = None
                self._cooldown_until = now + cfg.recovery_cooldown_s
                self._last_reason = 5
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "off", False,
                    self._debug(0, now, pose_xy, False))
            t_rel = self._release_elapsed(now)
            if t_rel >= cfg.max_release_s:
                self._retreat(now, 4, pose_xy)
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "failed-latch", True,
                    self._debug(3, now, pose_xy, True))
            if t_rel >= cfg.progress_window_s:
                if self._chord(pose_xy) < cfg.min_progress_m:
                    self._retreat(now, 3, pose_xy)
                    return LeafReleaseDecision(
                        False, (0.0, 0.0), "failed-latch", True,
                        self._debug(3, now, pose_xy, True))
            if self._plan is None:
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "release", False,
                    self._debug(2, now, pose_xy, False))
            try:
                kappa, _soft_free = self._plan(obstacles, leaf_obstacles)
            except Exception:  # noqa: BLE001 - fail closed to the hold
                return LeafReleaseDecision(
                    False, (0.0, 0.0), "release", False,
                    self._debug(2, now, pose_xy, False))
            v0 = cfg.release_speed_mps
            omega = float(np.clip(kappa * v0,
                                  -float(params.max_turn_rate),
                                  float(params.max_turn_rate)))
            v_cap = float(params.max_speed) - float(params.k_outer_wheel) \
                * abs(omega)
            v = float(min(v0, max(0.0, v_cap)))
            return LeafReleaseDecision(
                True, (v, omega), "release", False,
                self._debug(2, now, pose_xy, False))

        # st == "off": (re)start the charge on the stall gate.
        if (stopped and near > 0 and lrf > float(params.stop_distance)
                and blocked_free and now >= self._cooldown_until):
            self._state = "charge"
            self._zero_since = now
            return LeafReleaseDecision(
                False, (0.0, 0.0), "charge", False,
                self._debug(1, now, pose_xy, False))
        return LeafReleaseDecision(
            False, (0.0, 0.0), "off", False,
            self._debug(0, now, pose_xy, False))
