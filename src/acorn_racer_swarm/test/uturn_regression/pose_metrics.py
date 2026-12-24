#!/usr/bin/env python3
"""Generic pose-trail metrics for the umkehr/return-on-known-forward-path
regression (Paket B, terrain 950/980).

Every metric below is a property of the recorded (or replayed) trajectory
+ controller command stream alone.  Nothing here knows about a specific
seed, track layout or pose: the limits in :data:`DEFAULT_LIMITS` are
class-level, derived from the controller's own bounded-recovery semantics
(``scripts/core.py`` base 7443d8a) and NOT tuned to any single log:

* one legitimate recovery reverse is
  ``recovery_reverse_time * recovery_reverse_speed`` = 1.4 s * 1.2 m/s
  ~ 1.7 m of backward odometry; even a hard deadlock with up to 3 bounded
  reverses (the spin-escape channel engages after ``escape_after_rb``)
  stays below ~6 m.  -> backward cap 8 m / 10% of forward.
* the recovery counter ``rn`` grows once per reverse start; a robot that
  ever needs more than 4 bounded reverses in 180 s is cycling, not
  recovering.  -> episode cap 4.
* a second reverse WITHOUT at least 1.5 m of net forward progress in
  between is a stuck cycle; at most one such pair may occur (the second
  cycle is where the escape spin must take over).  -> repeat cap 1.
* re-entering the already driven forward route (after a U-turn) is
  bounded by the same reverse size: one reverse ~1.7 m back into the
  corridor, two ~3.4 m.  -> return-onto-visited cap 5 m.
* leaving the track (Streckenverlassen): the scored track is 0.8-1.8 m
  wide, so an in-track robot sees maize rows in BOTH side sectors well
  inside 2.0 m (an empty sector reads max_range = 12 m).  A corridor
  entry (both sides < 1.5 m) followed by a sustained phase with BOTH sides
  >= 2.0 m for >= 5 s is the robot crossing open field -- the observed
  pair_r3_980 / posetrail run_04 case (L=R=12, ~470 m straight).  -> cap 0 s
* legitimate stops: sheep crossing wait ``sheep_wait_timeout`` = 15 s,
  recovery hold 1.5 s (early) / 9 s (late) + reverse 1.4 s.  -> stall cap
  30 s and hold-time cap 20 s.

Samples are ``logparse.DbgSample`` (recorded) or the same-shape rows
produced by the offline replay harness.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

#: Class-level invariant limits (see module docstring for the derivation).
DEFAULT_LIMITS: dict[str, float] = {
    "backward_dist_max_m": 8.0,
    "backward_ratio_max": 0.10,
    "reverse_episodes_max": 4,
    "recovery_count_max": 4,
    "repeated_reverse_max": 1,
    "return_visited_max_m": 5.0,
    "max_stall_s": 30.0,
    "rhold_time_max_s": 20.0,
    "open_field_max_s": 0.0,
}

#: Command magnitude that counts as a reverse (recovery_reverse_speed=1.2).
REVERSE_CMD_V = -0.5
#: Minimum sustained duration for a reverse command episode (s).
REVERSE_EP_MIN_S = 0.5
#: Net forward progress between two reverse episodes that still counts as
#: "progress made" (m); below it the second reverse is a repeat.
REPEAT_FWD_GAP_M = 1.5
#: A cell of the visited-path grid (m).
VISITED_CELL_M = 1.5
#: A cell must have been driven >= this far behind the current forward
#: arc for re-entry to count as "return onto known forward path" (m).
VISITED_BEHIND_M = 4.0
#: Per-sample speed below which the robot counts as stalled (m/s).
STALL_SPEED_MPS = 0.10
#: Both side sectors at least this far (m) = "open field": an empty sector
#: reads params.max_range (12 m), while a 0.8-1.8 m track keeps maize rows
#: in both side sectors of an in-track robot well inside 2.0 m (even in
#: wide curves the walls are closer, or only ONE side opens transiently).
OPEN_FIELD_SIDE_M = 2.0
#: Corridor entry gate: the robot counts as "in the track" from the first
#: sample with both side sectors closer than this (m). The open start zone
#: BEFORE entry is allowed and never counts as off-track.
CORRIDOR_ENTRY_SIDE_M = 1.5
#: Minimum sustained duration (s) of an open-field phase after entry to
#: count as leaving the track (Streckenverlassen); transient spikes in
#: wide curves are ignored.
OPEN_FIELD_MIN_S = 5.0
#: A phase may skip at most this many non-matching samples (lidar dropout,
#: one-sided wall gaps) without breaking.
OPEN_FIELD_GAP_SAMPLES = 3


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class ReverseEpisode:
    t0: float
    t1: float
    dist_m: float


@dataclass
class TrailMetrics:
    """Aggregate trajectory metrics (all in metres / seconds)."""

    fwd_dist_m: float = 0.0
    bwd_dist_m: float = 0.0
    path_len_m: float = 0.0
    reverse_episodes: list[ReverseEpisode] = field(default_factory=list)
    repeated_reverse: int = 0
    return_visited_m: float = 0.0
    max_stall_s: float = 0.0
    max_rn: int = 0
    rec_frames: int = 0
    rhold_time_s: float = 0.0
    duration_s: float = 0.0
    open_field_s: float = 0.0
    n_samples: int = 0

    def violations(self, limits: dict[str, float] = DEFAULT_LIMITS) -> list[str]:
        """Return the list of violated invariants (empty == healthy)."""
        out: list[str] = []
        bwd_cap = max(limits["backward_dist_max_m"],
                       limits["backward_ratio_max"] * self.fwd_dist_m)
        if self.bwd_dist_m > bwd_cap:
            out.append(
                "backward odometry %.1f m exceeds cap %.1f m "
                "(fwd %.1f m)" % (self.bwd_dist_m, bwd_cap,
                                   self.fwd_dist_m))
        if len(self.reverse_episodes) > limits["reverse_episodes_max"]:
            out.append(
                "%d reverse episodes exceed cap %.0f"
                % (len(self.reverse_episodes), limits["reverse_episodes_max"]))
        if self.max_rn > limits["recovery_count_max"]:
            out.append(
                "recovery counter rn reached %d (cap %.0f)"
                % (self.max_rn, limits["recovery_count_max"]))
        if self.repeated_reverse > limits["repeated_reverse_max"]:
            out.append(
                "%d repeated reverses without %.1f m forward progress "
                "(cap %.0f)" % (self.repeated_reverse, REPEAT_FWD_GAP_M,
                                limits["repeated_reverse_max"]))
        if self.return_visited_m > limits["return_visited_max_m"]:
            out.append(
                "return onto already visited forward path %.1f m exceeds "
                "cap %.1f m" % (self.return_visited_m,
                                limits["return_visited_max_m"]))
        if self.max_stall_s > limits["max_stall_s"]:
            out.append(
                "max stall %.1f s exceeds cap %.0f s"
                % (self.max_stall_s, limits["max_stall_s"]))
        if self.rhold_time_s > limits["rhold_time_max_s"]:
            out.append(
                "recovery hold time %.1f s exceeds cap %.0f s"
                % (self.rhold_time_s, limits["rhold_time_max_s"]))
        if self.open_field_s > limits["open_field_max_s"]:
            out.append(
                "sustained off-track (Streckenverlassen): both side sectors "
                "open (>= %.1f m) for %.0f s after corridor entry exceeds "
                "cap %.0f s"
                % (OPEN_FIELD_SIDE_M, self.open_field_s,
                   limits["open_field_max_s"]))
        return out


def compute_trail_metrics(samples) -> TrailMetrics:
    """Compute :class:`TrailMetrics` over a sample sequence.

    ``samples`` is an iterable of objects/rows with attributes (or
    positions) ``t, x, y, yaw, v, w, rec, rn, rhold, L, R`` -- both
    ``logparse.DbgSample`` and the replay/fixture rows qualify.  The
    class-level :data:`DEFAULT_LIMITS` apply (see
    :meth:`TrailMetrics.violations`); they are never tuned per log.
    """
    m = TrailMetrics()
    if len(samples) < 2:
        return m
    m.n_samples = len(samples)
    m.duration_s = float(samples[-1].t - samples[0].t)

    # 1) Signed along-own-heading displacement per segment.
    fwd = 0.0
    bwd = 0.0
    for a, b in zip(samples, samples[1:]):
        dt = b.t - a.t
        if dt <= 0.0:
            continue
        dx = b.x - a.x
        dy = b.y - a.y
        L = math.hypot(dx, dy)
        m.path_len_m += L
        yaw_mid = _wrap(0.5 * (a.yaw + b.yaw))
        s = L * math.cos(yaw_mid - math.atan2(dy, dx)) if L > 1e-9 else 0.0
        if s > 0:
            fwd += s
        elif s < 0:
            bwd += -s
    m.fwd_dist_m = fwd
    m.bwd_dist_m = bwd

    # 2) Reverse-command episodes: maximal contiguous runs of
    #    cmd v <= REVERSE_CMD_V lasting at least REVERSE_EP_MIN_S.  A
    #    "repeat" is a second episode whose START is less than
    #    REPEAT_FWD_GAP_M (net chord) from the PREVIOUS episode's END --
    #    i.e. no net progress was made between the two reverses.  The
    #    chord (not the summed in-between path) is what counts: a robot
    #    that shuttles back and forth in a loop would otherwise look like
    #    it made progress.
    episodes: list[ReverseEpisode] = []
    ep_chord_gaps: list[float] = []
    prev_end_i: int | None = None
    i = 0
    n = len(samples)
    while i < n:
        if samples[i].v > REVERSE_CMD_V:
            i += 1
            continue
        j = i
        while j + 1 < n and samples[j + 1].v <= REVERSE_CMD_V:
            j += 1
        t0, t1 = samples[i].t, samples[j].t
        if t1 - t0 >= REVERSE_EP_MIN_S:
            d = 0.0
            for k in range(i, j + 1):
                if k + 1 < n:
                    d += math.hypot(samples[k + 1].x - samples[k].x,
                                    samples[k + 1].y - samples[k].y)
            episodes.append(ReverseEpisode(t0, t1, d))
            if prev_end_i is not None:
                ep_chord_gaps.append(math.hypot(
                    samples[i].x - samples[prev_end_i].x,
                    samples[i].y - samples[prev_end_i].y))
            prev_end_i = j
        i = j + 1
    m.reverse_episodes = episodes
    m.repeated_reverse = sum(
        1 for g in ep_chord_gaps if g < REPEAT_FWD_GAP_M)

    # 3) Return onto the already visited forward path (sign-agnostic).
    #    Any motion -- forward or reverse relative to the robot's own
    #    heading -- through a grid cell that was first driven >=
    #    VISITED_BEHIND_M behind the current forward arc counts.  After a
    #    U-turn the robot re-enters the already driven Hinweg with a
    #    flipped heading, so its motion there is "forward" in its new
    #    frame; a legitimate bounded recovery reverse (~1.7 m back)
    #    re-enters cells it drove seconds ago, where the arc gap is
    #    < 4 m and nothing is counted.
    cell = VISITED_CELL_M
    visited_fwd_arc: dict[tuple[int, int], float] = {}
    return_dist = 0.0
    fwd_arc = 0.0
    for a, b in zip(samples, samples[1:]):
        L = math.hypot(b.x - a.x, b.y - a.y)
        if L < 0.05:
            continue
        yaw_mid = _wrap(0.5 * (a.yaw + b.yaw))
        s = L * math.cos(yaw_mid - math.atan2(b.y - a.y, b.x - a.x))
        fwd_arc = max(0.0, fwd_arc + s)
        key = (int(b.x / cell), int(b.y / cell))
        first_arc = visited_fwd_arc.setdefault(key, fwd_arc)
        if fwd_arc - first_arc >= VISITED_BEHIND_M:
            return_dist += L
    m.return_visited_m = return_dist

    # 4) Max stall: longest time span with per-sample speed < 0.10 m/s.
    max_stall = 0.0
    stall_start: float | None = None
    for a, b in zip(samples, samples[1:]):
        dt = b.t - a.t
        if dt <= 0.0 or dt > 3.0:  # gap: log ended / not a stall
            stall_start = None
            continue
        speed = math.hypot(b.x - a.x, b.y - a.y) / dt
        if speed < STALL_SPEED_MPS:
            if stall_start is None:
                stall_start = a.t
            max_stall = max(max_stall, b.t - stall_start)
        else:
            stall_start = None
    m.max_stall_s = max_stall

    # 5) Controller-state counters straight from the recorded/replayed
    #    debug state.
    m.max_rn = max(int(s.rn) for s in samples)
    m.rec_frames = sum(1 for s in samples if int(s.rec) == 1)
    rhold = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(a.rhold) == 1 and b.t > a.t:
            rhold += b.t - a.t
    m.rhold_time_s = rhold

    # 6) Sustained off-track (Streckenverlassen): after the first corridor
    #    entry (both side sectors < CORRIDOR_ENTRY_SIDE_M), a phase with
    #    BOTH side sectors >= OPEN_FIELD_SIDE_M lasting >= OPEN_FIELD_MIN_S
    #    is the robot driving across open field off the track.  The open
    #    start zone before entry is allowed (hence the entry gate); a
    #    transient spike (< 5 s or one-sided only, gap-tolerant <= 3
    #    non-matching samples) does not count.
    open_s = 0.0
    entry = next(
        (i for i, s in enumerate(samples)
         if getattr(s, "L", 0.0) < CORRIDOR_ENTRY_SIDE_M
         and getattr(s, "R", 0.0) < CORRIDOR_ENTRY_SIDE_M),
        None)
    if entry is not None:
        phase_t0: float | None = None
        phase_t1: float | None = None
        gap = 0
        for i in range(entry, len(samples)):
            s = samples[i]
            op = (getattr(s, "L", 0.0) >= OPEN_FIELD_SIDE_M
                  and getattr(s, "R", 0.0) >= OPEN_FIELD_SIDE_M)
            if op:
                if phase_t0 is None:
                    phase_t0 = s.t
                phase_t1 = s.t
                gap = 0
            elif phase_t0 is not None:
                gap += 1
                if gap > OPEN_FIELD_GAP_SAMPLES:
                    if (phase_t1 is not None
                            and phase_t1 - phase_t0 >= OPEN_FIELD_MIN_S):
                        open_s += phase_t1 - phase_t0
                    phase_t0 = None
                    phase_t1 = None
        if (phase_t0 is not None and phase_t1 is not None
                and phase_t1 - phase_t0 >= OPEN_FIELD_MIN_S):
            open_s += phase_t1 - phase_t0
    m.open_field_s = open_s
    return m
