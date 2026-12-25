#!/usr/bin/env python3
"""Through-crawl (Hebel 2) supervisor for the stillstand recovery cycle.

SWE-Plan P1 (test/plans/stillstand_hold_and_crawl.md, A3-A5) plus the
trigger fix (test/plans/stillstand_trigger_fix.md): when the supervisor's
gate is open (no hold/reverse/escape machinery active, no sheep wait) it
samples its own odometry (t, x, y) per frame; once **8 s** of gate-open
samples (``TRIGGER_WINDOW_S``) exist and the net displacement (chord from
the oldest in-window sample to now) stays below **2 m**
(``cfg.max_crawl_m``), the planner corridor is closed
(``planner_stopped``), no sheep suspicion is present and the crawl is
not latched, the supervisor crawls slowly (<= 0.5 m/s, bounded time/
distance) along the best forward arc with a smaller clearance radius
(candidates 0.30 -> 0.24 m from the margin sweep). If no clearance
candidate opens, the arc with the lowest band point density (rows
0.30-0.62 m above ground) among the allowed arcs is taken; an arc with a
tall return (height > 0.62 m) on its path is forbidden and a blockage
with no measurable band density is fail-closed (no crawl).

The window trigger replaced the original "two failed reverses at the
same place" counter (run_06 evidence: with a 0.20 m spot-kill the counter
structurally can never reach 2 while the robot creeps/rotates in place --
cwr max 1.0 over the ~109 s stall, cw never 1). Short drives/rotations in
place keep the chord small and must NOT clear the trigger; continuous
motion > 2 m over 8 s naturally keeps it untriggered. Sheep waits
(``park``), episode ends, latch release and ``reset`` drop the window
(fresh re-arm). The failed-reverse counter (``count``/``spot``) is kept
for latch bookkeeping, episode progress and the ``cwr`` log continuity;
the window evidence shows up in the ``cwf`` (window full) / ``cwc``
(chord m) debug keys.

Abort without progress, time or distance limit, or fresh sheep suspicion
ends the episode and hands back to the existing bounded reverse
machinery; after two failed arcs the crawl latches until odom progress
from the latch pose or a free base corridor (plus a short cooldown).

Pure numpy/stdlib leaf module: no ROS, no track files, no seeds, no
ground truth. The arc planner is injected as a ``plan`` closure (the
core ``plan_corridor_arcs`` with an additive clearance keyword), so this
module stays testable offline. The flag itself is constructor-only on
``ControllerCore`` (default OFF, not a ``ControllerParams`` field).
"""

import dataclasses
import math

import numpy as np

__all__ = [
    "TRIGGER_WINDOW_S",
    "StillstandConfig",
    "StillstandDecision",
    "StillstandSupervisor",
]

# Trigger window length (wall-clock seconds of gate-open odometry
# samples). Documented source: two full blocked hold + reverse + cooldown
# cycles (~3.4 s each); the run_06/run_37 1 Hz stall evidence shows
# 7-13 s gate-open stall runs, so a single run fills the window. Module
# constant on purpose: ``StillstandConfig`` is frozen (its asdict is
# pinned by the characterization gate) and ``ControllerParams`` gains no
# new field. Deliberately distinct from the 3 s orbit-stuck window.
TRIGGER_WINDOW_S = 8.0


def _chord(a, b) -> float:
    """Planar distance between two (x, y) poses (odometry only)."""
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


@dataclasses.dataclass(frozen=True)
class StillstandConfig:
    """Knobs of the through-crawl supervisor (frozen; outside
    ``ControllerParams`` on purpose -- the characterization structure
    gate pins the dataclass asdict).

    Defaults follow the plan: 0.20 m odom chord as the progress scale
    (leaf-release/recovery calibration; still the scale of the
    kept failed-reverse counter and the latch release), 0.5 m/s crawl
    speed, 4 s / 2 m bounded episode (the 2 m is also the trigger's
    net-displacement limit, sourced from ``max_crawl_m`` -- the trigger
    window length itself is the module constant ``TRIGGER_WINDOW_S``,
    8 s), 1.0 s progress window, band 0.30-0.62 m
    (min_height to the real blocker ceiling from the 29-window
    diagnosis), clearance candidates 0.30/0.24 m from the sweep, arc
    evaluation window 2.5 m, lateral window 0.34 m, 0.5 s latch
    cooldown.
    """

    crawl_after_failed_reverses: int = 2
    min_progress_m: float = 0.20
    max_crawl_speed_mps: float = 0.5
    max_crawl_s: float = 4.0
    max_crawl_m: float = 2.0
    progress_window_s: float = 1.0
    band_z_min: float = 0.30
    band_z_max: float = 0.62
    clearance_candidates_m: tuple = (0.30, 0.24)
    # The radius sweep counts a candidate as "open" only when the best
    # arc is free beyond this length. It must sit above the stub returns
    # a person/bale produces at the reduced radius (free ~1.0 m on the
    # 0.25 m plan grid): those are exactly the fail-closed cases (T4).
    # While the planner is stopped (best free <= ~0.94 m on every arc)
    # the sweep can at most reach +0.06 m of free length per arc, so it
    # stays inert there and the density choice is the live decision.
    min_open_free_m: float = 1.5
    arc_window_s: float = 2.5
    arc_lateral_m: float = 0.34
    latch_cooldown_s: float = 0.5
    # Row-detection parameters of the band density metric: the band
    # points are histogrammed by lateral coordinate in ``row_bin_m``
    # bins; bins with at least ``row_min_points`` points are row
    # candidates, clusters closer than ``row_merge_m`` merge into one
    # row. The per-sample gap metric measures the distance to the
    # nearest row outside a deadband of ``row_deadband_m``.
    row_bin_m: float = 0.05
    row_min_points: int = 12
    row_merge_m: float = 0.15
    row_deadband_m: float = 0.02
    arc_samples: int = 101

    def __post_init__(self) -> None:
        for name in ("min_progress_m", "max_crawl_speed_mps", "max_crawl_s",
                     "max_crawl_m", "progress_window_s", "min_open_free_m",
                     "arc_window_s", "arc_lateral_m", "latch_cooldown_s",
                     "row_bin_m", "row_merge_m", "row_deadband_m"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError("StillstandConfig.%s must be positive" % name)
        if int(self.crawl_after_failed_reverses) < 1:
            raise ValueError("StillstandConfig.crawl_after_failed_reverses "
                             "must be >= 1")
        if int(self.row_min_points) < 1 or int(self.arc_samples) < 3:
            raise ValueError("StillstandConfig.row_min_points/arc_samples "
                             "must be positive")
        if self.band_z_min > self.band_z_max:
            raise ValueError("StillstandConfig: band_z_min > band_z_max")
        cand = [float(r) for r in self.clearance_candidates_m]
        if not cand or any(r <= 0.0 for r in cand) or cand != sorted(cand,
                                                                      reverse=True):
            raise ValueError("StillstandConfig.clearance_candidates_m must "
                             "be a non-empty descending positive tuple")


@dataclasses.dataclass(frozen=True)
class StillstandDecision:
    """One supervisor update outcome.

    ``state`` is ``idle`` (no trigger), ``active`` (crawl command to
    issue), ``latched`` (crawl disabled after two failed arcs),
    ``forbidden`` (trigger armed but the decision is locked: sheep
    suspicion / tall blockage / no measurable band density), ``abort``
    (episode ended by abort without progress/limit/suspicion; ``retreat``
    asks for the bounded reverse), or ``reopen`` (episode ended because
    the corridor opened). ``cmd`` is the crawl command on ``active``
    frames; ``retreat`` is set on ``abort``; everything else falls through
    to the normal behaviour path. ``debug`` carries the additive ``cw*``
    keys (set only while the flag is on).
    """

    state: str
    cmd: tuple | None
    retreat: bool
    kappa: float
    free: float
    mode: str
    debug: dict


def _arc_path(k: float, cfg: StillstandConfig) -> np.ndarray:
    """Constant-curvature arc of arclength up to ``cfg.arc_window_s``:
    (sin(ks)/k, (1-cos(ks))/k), the planner's arc parameterisation."""
    s = np.linspace(0.0, cfg.arc_window_s, int(cfg.arc_samples))
    if abs(k) < 1e-9:
        return np.column_stack((s, np.zeros_like(s)))
    return np.column_stack((np.sin(k * s) / k, (1.0 - np.cos(k * s)) / k))


def _detect_rows(band: np.ndarray, cfg: StillstandConfig) -> np.ndarray:
    """Lateral row positions of the band points (y histogram)."""
    ys = band[:, 1]
    lo, hi = float(ys.min()), float(ys.max())
    nb = int(round((hi - lo) / cfg.row_bin_m)) + 1
    hist, edges = np.histogram(ys, bins=nb)
    centers = 0.5 * (edges[:-1] + edges[1:])
    m = hist >= cfg.row_min_points
    rows: list = []
    last = None
    for cc in centers[m]:
        cc = float(cc)
        if last is None or cc - last > cfg.row_merge_m:
            rows.append(cc)
            last = cc
    return np.asarray(sorted(rows))


def _row_gap_mean(path: np.ndarray, rows: np.ndarray,
                  deadband: float) -> float:
    """Mean distance of the path samples to the nearest band row strictly
    outside the deadband (a sample sitting on a row measures the gap to
    the next row out). Low = dense row structure, high = sparse."""
    y = path[:, 1]
    r = rows[None, :]
    da = np.where(r > y[:, None] + deadband, r - y[:, None], np.inf)
    db = np.where(r < y[:, None] - deadband, y[:, None] - r, np.inf)
    return float(np.minimum(da, db).min(axis=1).mean())


def _hits_path(pxy: np.ndarray, path: np.ndarray, lateral: float) -> bool:
    """True if any point comes within ``lateral`` of the arc path."""
    d2 = ((pxy[:, None, :] - path[None, :, :]) ** 2).sum(axis=2)
    return bool((np.sqrt(d2) <= lateral).any(axis=1).any())


class StillstandSupervisor:
    """Failed-attempt counter, bounded crawl episodes, latch.

    ``plan`` is the injected arc planner:
    ``plan(obstacles, heights, clearance_radius_m) -> (curvatures,
    free_lengths)`` arrays over the planner's curvature candidates.
    """

    def __init__(
        self,
        config: StillstandConfig,
        plan,
        max_speed: float,
        max_turn_rate: float,
        k_outer_wheel: float,
    ) -> None:
        self.cfg = config
        self.plan = plan
        self.max_speed = float(max_speed)
        self.max_turn_rate = float(max_turn_rate)
        self.k_outer_wheel = float(k_outer_wheel)
        self.reset()

    # -- state ---------------------------------------------------------

    def reset(self) -> None:
        self.count = 0
        # Arming instant of the one-frame decision delay (None = not
        # armed): the trigger may only take effect from the frame after
        # it first held (window full + chord + planner stopped + no
        # suspicion).
        self.armed_t: float | None = None
        self.spot: tuple | None = None
        self.failed_arcs = 0
        self.latched = False
        self.latch_until = 0.0
        self.latch_pose: tuple | None = None
        self.tried_k: float | None = None
        self.active: dict | None = None
        # Odometry trigger window: (t, x, y) samples of gate-open frames
        # only (see update()); a sheep wait, an episode end, a latch
        # release or a full reset drops it (fresh re-arm).
        self._win: list = []

    # -- odom bookkeeping ----------------------------------------------

    def note_progress(self, now: float, pose) -> None:
        """Per-frame odom update (gate-open frames only).

        Spot-distance progress still kills the failed-reverse counter
        (``cwr`` continuity, latch bookkeeping), but must NOT reset the
        window trigger's arming: a short in-place drive/rotation
        (0.2-0.4 m) is exactly what the 8 s / 2 m window chord handles on
        its own -- the trigger clears through the chord, not through the
        spot logic (requirement: in-place shuffles must not clear the
        trigger).  A real move (> 2 m over the window) keeps the chord
        above ``max_crawl_m`` and the trigger simply does not hold.
        """
        if pose is None:
            return
        if (self.spot is not None
                and _chord(self.spot, pose) >= self.cfg.min_progress_m):
            # Odom moved the robot away from the failed-reverse spot:
            # the counter dies (spot is kept -- no re-arm at the new
            # place until a full reset).
            self.count = 0
        ep = self.active
        if ep is not None:
            if _chord(ep["last_pose"], pose) >= self.cfg.min_progress_m:
                ep["last_pose"] = pose
                ep["last_t"] = now
            if not ep["progressed"] \
                    and _chord(ep["pose0"], pose) >= self.cfg.min_progress_m:
                ep["progressed"] = True

    def note_reverse(self, pose, chord: float) -> None:
        """End of one bounded reverse attempt: success re-arms (the
        robot moved), a failure at the same spot accumulates, a failure
        at a different place kills the counter without re-arming."""
        if pose is None:
            return
        if (self.spot is not None
                and _chord(self.spot, pose) >= self.cfg.min_progress_m):
            self.count = 0
            self.armed_t = None
            return
        if chord >= self.cfg.min_progress_m:
            self.count = 0
            self.spot = None
            self.armed_t = None
            return
        if self.spot is None:
            self.spot = pose
        self.count += 1

    # -- trigger window ----------------------------------------------------

    def _window_full(self, now: float) -> bool:
        """8 s of gate-open odometry evidence: the oldest sample must be
        at least a full window old BEFORE the strict 8 s drop below.
        (After the drop the oldest in-window sample is always strictly
        newer than now - 8, so a span test on the post-drop window could
        never reach 8.0 -- e.g. 1 Hz logging caps its span at ~7.3 s.)
        """
        win = self._win
        return bool(win) and (now - win[0][0]) >= TRIGGER_WINDOW_S

    def _window_sample(self, now: float, pose) -> None:
        """One gate-open odometry sample (drops stale, then appends)."""
        if pose is None:
            return
        win = self._win
        cutoff = now - TRIGGER_WINDOW_S
        while win and win[0][0] < cutoff:
            win.pop(0)
        win.append((now, float(pose[0]), float(pose[1])))

    def _window_chord(self, pose) -> float:
        """Net displacement from the oldest in-window sample to now."""
        win = self._win
        if not win or pose is None:
            return 0.0
        return _chord((win[0][1], win[0][2]), pose)

    # -- episode lifecycle ----------------------------------------------

    def park(self, now: float, pose, count_as_failure: bool = False) -> None:
        """Terminate a running episode without a command (NO_CLOUD,
        sheep wait, spin): keep the counter and the latch state. A sheep
        wait also drops the trigger window (the "no sheep wait" rule):
        after the wait the stall evidence must be fresh (and the arming
        re-arms with it -- the delay must not carry over from before
        the wait)."""
        self._win.clear()
        self.armed_t = None
        if self.active is None:
            return
        self._end_episode(now, pose, failed=count_as_failure, reason="park")

    def _end_episode(self, now: float, pose, failed: bool,
                    reason: str) -> None:
        ep = self.active
        self.active = None
        # Fresh re-arm: the stall evidence from before the episode no
        # longer counts; the window refills on subsequent gate-open
        # frames and the one-frame decision delay re-arms with it (a
        # stale arming instant must not carry over the episode end).
        self._win.clear()
        self.armed_t = None
        if ep is None:
            return
        if failed:
            self.failed_arcs += 1
            self.tried_k = float(ep["k"])
            if self.failed_arcs >= 2:
                self.latched = True
                self.latch_until = now + self.cfg.latch_cooldown_s
                self.latch_pose = pose
        else:
            self.tried_k = None

    # -- arc decision ----------------------------------------------------

    def _decide_arc(self, obstacles, heights):
        """Clearance sweep (0.30 -> 0.24), else band-density choice over
        the allowed arcs. Returns (kappa, free, mode, ok)."""
        cfg = self.cfg
        if obstacles is None or obstacles.size == 0 or heights is None:
            return None, 0.0, "f", False
        band = obstacles[(heights >= cfg.band_z_min)
                         & (heights <= cfg.band_z_max)]
        if band.size == 0:
            # Fail-closed: no measurable band density on any arc.
            return None, 0.0, "f", False
        tall = obstacles[heights > cfg.band_z_max]
        ks_last = None
        frees_last = None
        for i, radius in enumerate(cfg.clearance_candidates_m):
            ks, frees = self.plan(obstacles, heights, float(radius))
            ks_last, frees_last = np.asarray(ks), np.asarray(frees)
            j = int(np.argmax(frees))
            if float(frees[j]) > cfg.min_open_free_m:
                return (float(ks[j]), float(frees[j]),
                        "o30" if i == 0 else "o24", True)
        rows = _detect_rows(band, cfg)
        if rows.size == 0:
            return None, 0.0, "f", False
        best_idx = None
        best_key = None
        for idx in range(len(ks_last)):
            k = float(ks_last[idx])
            if self.tried_k is not None and abs(k - self.tried_k) < 1e-9:
                continue  # second arc must differ from the failed one
            path = _arc_path(k, cfg)
            if tall.size and _hits_path(tall[:, :2], path,
                                        cfg.arc_lateral_m):
                continue  # forbidden: tall return on the arc path
            key = (_row_gap_mean(path, rows, cfg.row_deadband_m),
                   abs(k), k)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            return None, 0.0, "f", False
        return (float(ks_last[best_idx]), float(frees_last[best_idx]),
                "d", True)

    # -- per-frame update -------------------------------------------------

    def update(self, now, pose, planner_stopped: bool, suspicion: bool,
               obstacles, heights) -> StillstandDecision:
        cfg = self.cfg
        # Latch release: cooldown over AND (odom progress from the latch
        # pose OR a free base corridor -- the planner drives again).
        if self.latched and now >= self.latch_until:
            progressed = (pose is not None and self.latch_pose is not None
                          and _chord(self.latch_pose, pose)
                          >= cfg.min_progress_m)
            if progressed or not planner_stopped:
                self.latched = False
                self.latch_until = 0.0
                self.latch_pose = None
                self.count = 0
                self.spot = None
                self.failed_arcs = 0
                self.armed_t = None
                self._win.clear()

        # Active episode: check the aborts in priority order
        # (fresh suspicion > time > distance > no-progress > reopen).
        ep = self.active
        if ep is not None:
            if suspicion:
                self._end_episode(now, pose, failed=True,
                                  reason="suspicion")
                return self._abort_decision(pose)
            if now - ep["t0"] >= cfg.max_crawl_s:
                self._end_episode(now, pose, failed=True, reason="time")
                return self._abort_decision(pose)
            if pose is not None \
                    and _chord(ep["pose0"], pose) >= cfg.max_crawl_m:
                self._end_episode(now, pose, failed=True,
                                  reason="distance")
                return self._abort_decision(pose)
            if (pose is not None
                    and now - ep["last_t"] >= cfg.progress_window_s
                    and _chord(ep["last_pose"], pose)
                    < cfg.min_progress_m):
                self._end_episode(now, pose, failed=True, reason="noprog")
                return self._abort_decision(pose)
            if not planner_stopped:
                self._end_episode(now, pose, failed=not ep["progressed"],
                                  reason="reopen")
                return StillstandDecision(
                    state="reopen", cmd=None, retreat=False, kappa=0.0,
                    free=ep["free"], mode=ep["mode"],
                    debug={"cw": 0, "cwr": self.count,
                           "cwp": 1 if ep["progressed"] else 0})
            k = float(ep["k"])
            v0 = min(cfg.max_crawl_speed_mps, self.max_speed)
            w = float(np.clip(k * v0, -self.max_turn_rate,
                              self.max_turn_rate))
            v = min(v0, self.max_speed - self.k_outer_wheel * abs(w))
            return StillstandDecision(
                state="active", cmd=(v, w), retreat=False, kappa=k,
                free=ep["free"], mode=ep["mode"],
                debug={
                    "cw": 1,
                    "cwr": self.count,
                    "cwd": _chord(ep["pose0"], pose) if pose is not None
                    else 0.0,
                    "cwt": now - ep["t0"],
                    "cwp": 1 if ep["progressed"] else 0,
                    "cwb": ep["mode"],
                })

        # Idle: window trigger with the one-frame decision delay: the
        # arming instant is latched on the first frame the full-window
        # condition holds and the arc decision is taken from the next
        # frame on, so the same frame's suspicion cluster and odom chord
        # can never race the trigger.  The sample is taken BEFORE the
        # full-window test (the test needs the pre-drop oldest sample;
        # see _window_full), so "full" means: a gate-open sample at
        # least TRIGGER_WINDOW_S old existed at the start of this frame
        # and the net displacement from the oldest in-window sample to
        # now stays below max_crawl_m (2 m) while the planner is
        # stopped, no sheep suspicion is present and the crawl is not
        # latched.
        full = self._window_full(now)
        self._window_sample(now, pose)
        triggered = (pose is not None
                     and full
                     and self._window_chord(pose) < cfg.max_crawl_m
                     and planner_stopped
                     and not suspicion
                     and not self.latched)
        if triggered and self.armed_t is None:
            self.armed_t = now
            triggered = False
        if not triggered or now <= self.armed_t:
            return StillstandDecision(
                state="latched" if self.latched else "idle", cmd=None,
                retreat=False, kappa=0.0, free=0.0,
                mode="l" if self.latched else "",
                debug={"cw": 2 if self.latched else 0,
                       "cwr": self.count,
                       "cwf": 1 if full else 0,
                       "cwc": round(self._window_chord(pose), 3)})

        k, free, mode, ok = self._decide_arc(obstacles, heights)
        if not ok:
            return StillstandDecision(
                state="forbidden", cmd=None, retreat=False, kappa=0.0,
                free=0.0, mode="f",
                debug={"cw": 3, "cwr": self.count, "cwb": "f"})
        self.active = {
            "k": k, "free": free, "mode": mode,
            "t0": now, "pose0": pose,
            "last_t": now, "last_pose": pose, "progressed": False,
        }
        self.tried_k = k
        v0 = min(cfg.max_crawl_speed_mps, self.max_speed)
        w = float(np.clip(k * v0, -self.max_turn_rate, self.max_turn_rate))
        v = min(v0, self.max_speed - self.k_outer_wheel * abs(w))
        return StillstandDecision(
            state="active", cmd=(v, w), retreat=False, kappa=k, free=free,
            mode=mode,
            debug={
                "cw": 1, "cwr": self.count, "cwd": 0.0, "cwt": 0.0,
                "cwp": 0, "cwb": mode,
            })

    def _abort_decision(self, pose) -> StillstandDecision:
        return StillstandDecision(
            state="latched" if self.latched else "abort", cmd=None,
            retreat=True, kappa=0.0, free=0.0,
            mode="l" if self.latched else "a",
            debug={"cw": 2 if self.latched else 0,
                    "cwr": self.count,
                    "cwb": "l" if self.latched else "a"})
