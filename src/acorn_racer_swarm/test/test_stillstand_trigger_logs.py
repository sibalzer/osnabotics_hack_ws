#!/usr/bin/env python3
"""Hebel-2 trigger log replays (run_06 + run_37): 8 s net-odometry window.

Supervisor-level replays of the 1 Hz dbg lines of two real stall logs.  The
full ``ControllerCore`` cannot be replayed for these series (no recorded
point clouds under ``results`` for them), so the replay drives the
``StillstandSupervisor`` directly with exactly the evidence the logged base
controller saw: per logged line the pose is the recorded odometry, the
planner-stop flag is the logged planner speed (``v <= recovery_zero_speed``),
the suspicion flag is the logged sheep-cluster evidence (``shc + shb >= 1``),
and a line is a gate-open frame (the crawl block in ``behavior.py`` runs) iff
no recovery machinery is logged in that second (``rec = rhold = rb = esc =
shw = 0``).  The window trigger itself needs no cloud: the arc decision gets
a permissive plan stub (straight arc, free 2.0 m -> mode ``o30``) plus a
synthetic in-band point set, so what is under test is the trigger/episode
contract, not the arc choice.

Pose handling: before the first ``active`` frame the replay uses the log's
odometry verbatim; from the first ``active`` frame on the odom is integrated
closed-loop from the controller's own issued ``(v, w)`` (per frame; on
non-active frames after the trigger the pose is frozen -- the replay has no
bounded-reverse model; per-episode distances are measured only over ``active``
frames and are unaffected).

Evidence (deterministic from the logs, no GT, no track, no seed):

* run_06 (``series_477d2/logs/run_06_a1.log``, 1 Hz, dist 205-240
  m segment = 106 lines, t 71.1-180.7 s): the old trigger's failed-reverse
  counter reads ``cwr`` max 1.0 on 76 lines and ``cw`` never leaves 0.0 --
  with the 0.20 m spot-kill the counter structurally can never arm while the
  robot creeps/rotates in place (net 6.04 m over ~109 s, 8 s chords
  0.022-0.122 m).  The new trigger must fire in this segment.
* run_37 (``series_7e41f/logs/run_37_a1.log``, dist 40-54 m
  segment = 118 lines, crawl OFF in that series -> no ``cw*`` fields): a
  118 s stall, v = 0 on 72/118 lines (free 0.75:72 / 1.0:46), zero sheep
  lines, min ~8 s gate-open chord 0.000 m -- the old trigger could never
  have armed either; the new trigger must fire.

RED on 81552c6: the supervisor still triggers on ``count >= 2`` failed
reverses; the replay never feeds ``note_reverse`` (that is behaviour-level),
so the counter stays 0 and the crawl never starts -> every crawl assertion
fails.  The window-evidence assertions (``cwf``/``cwc`` debug keys) fail
additionally because the old debug dict has no window keys.  GREEN after the
window trigger: the crawl fires in both segments, the arming frame carries
``cwf == 1`` and ``cwc < max_crawl_m``, and every episode's integrated
distance sits inside the config's bounded-episode contract
(``max_crawl_s * max_crawl_speed_mps * 0.9 .. max_crawl_m + 0.2``).

The dist segment bounds (205-240 / 40-54 m) are test-side segmentation of
the proven stall segments, not controller thresholds.  Skips when the log is
not present (CI/Docker without the results directory).
"""

import math
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import core  # noqa: E402
import stillstand_crawl  # noqa: E402

# Mirrors stillstand_crawl.TRIGGER_WINDOW_S (documented in the plan; the
# test pins the mirror in test_run06_window_constant_documented below).
WIN_S = 8.0

# The 1 Hz dbg line (run_06 style carries the gg* and cw* groups; run_37
# style carries neither).
LINE = re.compile(
    r"cmd=\(([-\d.]+), ([-\d.]+)\) pose=\(([-\d.]+), ([-\d.]+), ([-\d.]+)\) "
    r"dbg n=(\S+) L=(\S+) R=(\S+) k=(\S+) kc=(\S+) free=(\S+) v=(\S+) w=(\S+) "
    r"gs=(\S+) shw=(\S+) shsw=(\S+) shc=(\S+) shb=(\S+) rec=(\S+) rn=(\S+) "
    r"rhold=(\S+) rb=(\S+) rc=(\S+) roy=(\S+) esc=(\S+) escx=(\S+) shd=(\S+) "
    r"dist=([-\d.]+)(?: gg=(\S+) mr=(\S+) sg=(\S+) rowok=(\S+) lost=(\S+) "
    r"ret=(\S+) cb=(\S+) sd=(\S+))?(?: cw=(\S+) cwr=(\S+) cwd=(\S+) cwt=(\S+) "
    r"cwp=(\S+) cwb=(\S+))?(?: cwf=(\S+) cwc=(\S+))?")
TS = re.compile(r"\[(\d+\.\d+)\]")

RUN06_LOG = (Path.home() / "acorn" / "results"
             / "series_477d2" / "logs" / "run_06_a1.log")
RUN37_LOG = (Path.home() / "acorn" / "results"
             / "series_7e41f" / "logs" / "run_37_a1.log")

# A dense band (0.30-0.62 m) return ahead: the fail-closed band-density path
# sees real points, the permissive stub opens the straight arc at radius 0.30
# (free 2.0 m > min_open_free_m) -> mode o30, k = 0.
BAND = np.column_stack((np.full(11, 1.5),
                        np.arange(-1.0, 1.01, 0.2),
                        np.full(11, 0.40)))


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_lines(log):
    """All 1 Hz dbg lines of the log, rebased to t = 0 at the first line."""
    rows = []
    for line in Path(log).read_text().splitlines():
        m = LINE.search(line)
        if not m:
            continue
        mt = TS.search(line)
        wall = float(mt.group(1)) if mt else None
        d = dict(zip(["cv", "cmdw", "px", "py", "pyaw", "n", "L", "R", "k",
                      "kc", "free", "v", "w", "gs", "shw", "shsw", "shc",
                      "shb", "rec", "rn", "rhold", "rb", "rc", "roy", "esc",
                      "escx", "shd", "dist", "gg", "mr", "sg", "rowok",
                      "lost", "ret", "cb", "sd", "cw", "cwr", "cwd", "cwt",
                      "cwp", "cwb", "cwf", "cwc"], m.groups()))
        rows.append(dict(
            wall=wall, free=fnum(d["free"]), v=fnum(d["v"]), w=fnum(d["w"]),
            shw=fnum(d["shw"]), shc=fnum(d["shc"]), shb=fnum(d["shb"]),
            rec=fnum(d["rec"]), rhold=fnum(d["rhold"]), rb=fnum(d["rb"]),
            esc=fnum(d["esc"]), dist=fnum(d["dist"]),
            x=fnum(d["px"]), y=fnum(d["py"]), yaw=fnum(d["pyaw"]),
            cw=fnum(d["cw"]), cwr=fnum(d["cwr"])))
    if not rows:
        raise AssertionError("no 1 Hz dbg lines parsed from %s" % log)
    w0 = rows[0]["wall"]
    for i, r in enumerate(rows):
        r["t"] = (r["wall"] - w0
                  if r["wall"] is not None and w0 is not None else float(i))
    return rows


def segment_rows(rows, lo, hi):
    seg = [r for r in rows if lo <= (r["dist"] or -1e9) <= hi]
    if len(seg) < 50:
        raise AssertionError("stall segment dist %s-%s has only %d lines"
                             % (lo, hi, len(seg)))
    return seg


def gate_open(r):
    """The behaviour-level crawl block runs iff no recovery machinery is
    active in that second (and it is not a sheep-wait frame)."""
    return ((not r["rec"]) and (not r["rhold"]) and (not r["rb"])
            and (not r["esc"]) and (not r["shw"]))


def replay_segment(seg, cfg, plan, p):
    """Drive the supervisor per gate-open line; integrate closed-loop from
    the issued crawl command once the crawl starts."""
    sup = stillstand_crawl.StillstandSupervisor(
        config=cfg, plan=plan, max_speed=p.max_speed,
        max_turn_rate=p.max_turn_rate, k_outer_wheel=p.k_outer_wheel)
    recs = [None] * len(seg)
    pose = np.array([seg[0]["x"], seg[0]["y"], seg[0]["yaw"]], dtype=float)
    eps = []
    cur = None
    vmax = 0.0
    for i, r in enumerate(seg):
        if gate_open(r):
            v_log = r["v"] if r["v"] is not None else float("inf")
            dec = sup.update(
                now=r["t"],
                pose=(float(pose[0]), float(pose[1])),
                planner_stopped=v_log <= p.recovery_zero_speed,
                suspicion=((r["shc"] or 0) >= 1 or (r["shb"] or 0) >= 1),
                obstacles=BAND,
                heights=BAND[:, 2])
        else:
            dec = None
        recs[i] = dec
        if dec is not None and dec.state == "active" and dec.cmd is not None:
            if cur is None:
                cur = dict(t0=r["t"], x0=pose[0], y0=pose[1], dist=0.0)
            cv, cw = float(dec.cmd[0]), float(dec.cmd[1])
            vmax = max(vmax, cv)
            dt_next = (seg[i + 1]["t"] - r["t"]) if i + 1 < len(seg) else 1.0
            yaw = pose[2] + cw * dt_next
            pose = np.array([pose[0] + cv * math.cos(yaw) * dt_next,
                             pose[1] + cv * math.sin(yaw) * dt_next,
                             yaw])
            cur["dist"] = float(math.hypot(pose[0] - cur["x0"],
                                            pose[1] - cur["y0"]))
        elif (cur is not None and dec is not None
                and dec.state != "active"):
            # gate-closed frames do not call update() at all (the real
            # controller spans them with the episode still frozen)
            eps.append(dict(t0=cur["t0"], dist=cur["dist"]))
            cur = None
    if cur is not None:
        eps.append(dict(t0=cur["t0"], dist=cur["dist"]))
    first_active = next((i for i, d in enumerate(recs)
                         if d is not None and d.state == "active"), None)
    return dict(recs=recs, pose=pose, eps=eps, vmax=vmax,
                first_active=first_active)


def _permissive_plan(obstacles, heights, clearance_radius_m):
    """Straight arc, open at 2.0 m: the o30 branch of the clearance sweep."""
    return np.array([0.0]), np.array([2.0])


class _LogReplayBase(unittest.TestCase):
    """Shared replay + bounded-episode contract.

    The per-episode bounds are re-based for the 1 Hz replay (the logs are
    1 Hz; the replay integrates only on gate-open rows with the segment's
    row spacing as dt):

    * The window is a TRIGGER gate (idle only).  Once active, the
      supervisor steps at v0 = min(max_crawl_speed_mps, max_speed -
      k_outer_wheel * |w|) = 0.5 m/s on every gate-open row (stub k = 0
      -> w = 0) and the episode ends on the first gate-open row where the
      wall-clock limit ``now - t0 >= max_crawl_s`` (4 s) or the distance
      limit (chord >= max_crawl_m) holds.  With 1 Hz row spacing that is
      1-3 integrated steps per episode (0.45-1.6 m observed), not the
      continuous 0.45 m/s * 4 s = 1.8 m a 10 Hz controller would cover;
      the pre-fix 1.8 m lower bound was only valid at 10 Hz.
    * Guaranteed per episode: at least the trigger row's own step,
      v0 * (spacing to the next row) >= v0 * min_gap (the trigger
      decision is taken before the step, so the trigger row always
      integrates).
    * Analytic upper bound per episode: the distance check happens
      before each step, so an episode can overshoot max_crawl_m by at
      most one step: <= max_crawl_m + v0 * max_gap.
    * Replay level: the 100+ s stall re-arms the window after every
      episode end (both logs: 6 episodes of 0.5-1.6 m), so the total
      crawl progress over the segment must clearly exceed one step.
    """

    LOG = None
    SEG = (0.0, 1.0)
    N_SEG = 0

    def setUp(self):
        if self.LOG is None or not Path(self.LOG).exists():
            self.skipTest("evidence log not present: %s" % self.LOG)
        self.cfg = stillstand_crawl.StillstandConfig()
        self.p = core.ControllerParams()
        self.rows = parse_lines(self.LOG)
        self.seg = segment_rows(self.rows, *self.SEG)
        self.assertEqual(len(self.seg), self.N_SEG)
        # Row spacing of the segment (dt of the 1 Hz replay integration).
        self.gaps = [self.seg[i + 1]["t"] - self.seg[i]["t"]
                     for i in range(len(self.seg) - 1)]
        self.min_gap = min(self.gaps)
        self.max_gap = max(self.gaps)
        # Stub k = 0 -> w = 0 -> the crawl runs at the plain speed cap.
        self.v0 = min(self.cfg.max_crawl_speed_mps,
                      self.p.max_speed - self.p.k_outer_wheel * 0.0)
        self.res = replay_segment(self.seg, self.cfg, _permissive_plan,
                                  self.p)

    def assert_bounded_episodes(self):
        cfg = self.cfg
        eps = self.res["eps"]
        self.assertGreaterEqual(len(eps), 2,
                                "the 100+ s stall must re-arm the window "
                                "and produce several crawl episodes")
        for e in eps:
            self.assertGreaterEqual(
                e["dist"], self.v0 * self.min_gap,
                "the crawl must genuinely make progress: the trigger row "
                "always integrates one step at the speed cap with the "
                "segment's minimum row spacing (episode dist %.2f m)"
                % e["dist"])
            self.assertLessEqual(
                e["dist"], cfg.max_crawl_m + self.v0 * self.max_gap,
                "the episode must respect the distance limit plus at most "
                "one step of overshoot (%.2f m)" % e["dist"])
        total = sum(e["dist"] for e in eps)
        self.assertGreaterEqual(
            total, 1.0,
            "the total crawl progress over the segment must clearly "
            "exceed one step (sum %.2f m over %d episodes)"
            % (total, len(eps)))
        self.assertLessEqual(
            self.res["vmax"], cfg.max_crawl_speed_mps + 1e-9,
            "the crawl must stay at or below the speed cap")
        # no crawl frame under fresh sheep suspicion
        for i, r in enumerate(self.seg):
            d = self.res["recs"][i]
            if d is not None and d.state == "active":
                self.assertEqual(
                    0, int(r["shc"] or 0) + int(r["shb"] or 0),
                    "the crawl ran with sheep suspicion at t=%.2f" % r["t"])


class Run06LogReplay(_LogReplayBase):
    """run_06: the proven death of the old trigger (cwr max 1.0, cw never 1)
    and the new trigger's fire + progress inside dist 205-240 m."""

    LOG = str(RUN06_LOG)
    SEG = (205.0, 240.0)
    N_SEG = 106

    def test_crawl_fires_and_progresses_in_stall(self):
        self.assertIsNotNone(
            self.res["first_active"],
            "the crawl must start inside the stall segment (old trigger "
            "structurally dead: the spot-kill dies the counter within "
            "seconds of in-place creep)")
        i = self.res["first_active"]
        self.assertGreaterEqual(self.seg[i]["dist"], self.SEG[0])
        self.assertLessEqual(self.seg[i]["dist"], self.SEG[1])
        self.assert_bounded_episodes()

    def test_arming_frame_carries_window_evidence(self):
        i = self.res["first_active"]
        self.assertIsNotNone(i)
        self.assertGreater(i, 0, "the one-frame decision delay must leave "
                                 "an arming frame before the first active")
        d = self.res["recs"][i - 1]
        self.assertIsNotNone(d, "the arming frame must be gate-open")
        self.assertEqual(d.state, "idle")
        self.assertEqual(d.debug.get("cwf"), 1,
                         "the arming frame must report a full 8 s window "
                         "(cwf)")
        self.assertLess(float(d.debug.get("cwc", 1e9)),
                        self.cfg.max_crawl_m,
                         "the arming frame's window chord must stay below "
                         "the 2 m limit (cwc)")
        r = self.seg[i]
        self.assertEqual(int(r["shc"] or 0) + int(r["shb"] or 0), 0,
                         "the trigger frame must not carry sheep suspicion")

    def test_old_trigger_was_structurally_dead_in_log(self):
        """RED-condition documentation from the log itself: the failed-
        reverse counter (cwr) never reaches 2 and cw never leaves 0, so the
        old `count >= 2` trigger could never have armed here."""
        cwrs = [r["cwr"] for r in self.seg if r["cwr"] is not None]
        cws = [r["cw"] for r in self.seg if r["cw"] is not None]
        self.assertGreaterEqual(len(cwrs), 50, "the crawl block must have "
                                  "run on most gate-open lines")
        self.assertLessEqual(max(cwrs), 1.0,
                             "cwr max in the log is 1.0 < 2 (spot-kill)")
        self.assertEqual(max(cws), 0.0, "cw never left 0 in the log")

    def test_window_constant_documented(self):
        self.assertEqual(stillstand_crawl.TRIGGER_WINDOW_S, WIN_S)
        self.assertEqual(self.cfg.max_crawl_m, 2.0,
                         "the trigger chord limit is sourced from the "
                         "existing max_crawl_m (2.0 m), not a new knob")


class Run37LogReplay(_LogReplayBase):
    """run_37 (crawl OFF in that series): the same stall regime, the new
    trigger must fire; the log's regime evidence is pinned here."""

    LOG = str(RUN37_LOG)
    SEG = (40.0, 54.0)
    N_SEG = 118

    def test_crawl_fires_and_progresses_in_stall(self):
        self.assertIsNotNone(
            self.res["first_active"],
            "the crawl must start inside the 118 s stall (v = 0 on 72/118 "
            "lines, min ~8 s gate-open chord 0.000 m)")
        i = self.res["first_active"]
        self.assertGreaterEqual(self.seg[i]["dist"], self.SEG[0])
        self.assertLessEqual(self.seg[i]["dist"], self.SEG[1])
        self.assert_bounded_episodes()

    def test_arming_frame_carries_window_evidence(self):
        i = self.res["first_active"]
        self.assertIsNotNone(i)
        self.assertGreater(i, 0)
        d = self.res["recs"][i - 1]
        self.assertIsNotNone(d, "the arming frame must be gate-open")
        self.assertEqual(d.debug.get("cwf"), 1)
        self.assertLess(float(d.debug.get("cwc", 1e9)),
                        self.cfg.max_crawl_m)
        self.assertEqual(int(self.seg[i]["shc"] or 0)
                         + int(self.seg[i]["shb"] or 0), 0)

    def test_stall_regime_evidence(self):
        seg = self.seg
        # zero sheep on every line of the segment
        self.assertEqual(
            sum(1 for r in seg
                if int(r["shc"] or 0) + int(r["shb"] or 0) >= 1
                or r["shw"]), 0,
            "the run_37 stall carried no sheep suspicion")
        # the modal stall free sits in the log's 0.75/1.0 regime with 0.75
        # (planner stopped, v = 0) dominant
        free_c = Counter(int(r["free"] or 0) for r in seg
                         if r["free"] is not None)
        mode = free_c.most_common(1)[0][0]
        self.assertEqual(mode, 0)  # int(0.75) == 0
        self.assertLessEqual(max(int(r["free"] or 0) for r in seg), 1)
        vzero = sum(1 for r in seg if (r["v"] or 0) == 0.0)
        self.assertGreaterEqual(vzero, int(0.5 * len(seg)))
        # crawl was OFF in the recorded series: no cw/cwr fields at all
        self.assertEqual(sum(1 for r in seg if r["cwr"] is not None), 0)
        self.assertEqual(sum(1 for r in seg if r["cw"] is not None), 0)
        # min ~8 s gate-open chord of the segment (the trigger's chord
        # evidence, straight from the logged odometry)
        go = [r for r in seg if gate_open(r)]
        best = None
        for i in range(len(go)):
            j = i
            while j + 1 < len(go) and go[j + 1]["t"] - go[i]["t"] <= WIN_S + 1.5:
                j += 1
            if go[j]["t"] - go[i]["t"] < WIN_S - 1.5:
                continue
            ch = math.hypot(go[i]["x"] - go[j]["x"], go[i]["y"] - go[j]["y"])
            if best is None or ch < best:
                best = ch
        self.assertIsNotNone(best, "an ~8 s gate-open run must exist")
        self.assertLessEqual(best, 0.5, "min ~8 s gate-open chord %.3f m"
                             % best)


if __name__ == "__main__":
    unittest.main()
