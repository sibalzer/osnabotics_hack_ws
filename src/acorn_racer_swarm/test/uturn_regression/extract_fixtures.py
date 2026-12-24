#!/usr/bin/env python3
"""Extract the diagnostic regression fixtures from REAL run logs.

Sources (all read-only; no other worktree is modified):

* ``round1_terrain_dev/logs`` in the main repo
  (``$ACORN_MAIN_REPO/src/acorn_racer_swarm/test/results/round1_terrain_dev/
  logs``; ``ACORN_MAIN_REPO`` defaults to
  ``osnabotics_hack_ws``): the 950 m
  (seed 990001) runs 01..03 and the 980 m (seed 990004) runs 10..12,
  controller base 7443d8a.
* ``posetrail_eval/logs`` in the ``swarm-posetrail-eval`` worktree, a
  sibling of this script's own worktree
  (``$ACORN_WORKTREE_ROOT/swarm-posetrail-eval/src/acorn_racer_swarm/test/
  results/posetrail_eval/logs``; ``ACORN_WORKTREE_ROOT`` defaults to the
  directory that holds the worktrees, derived from this file's location):
  the 950 m
  (seed 990001) runs 01..02 (same track; the controller of that worktree,
  same bounded-recovery design) and the 980 m (seed 990004) run_04 -- the
  real Streckenverlassen (leave-the-track) case: off the corridor near the
  start, then ~470 m across open field (side sectors open, L=R=12 m).
  Stand-in for the pair_r3_980 case (no separate log on the host).
* the deterministic ``ss_curve`` / ``s_curve`` sine-corridor scene fixtures
  (pure functions of their parameters; see ``s_curve_scene.py``).

Each log fixture is the 1 Hz recorded pose/time/command/recovery-state
history of the OLD controller in that run -- diagnostic test data only.
The controller must never read these files or any track layout / seed;
they exist so the regression tests can check class-level invariants
(bounded backward travel, bounded recovery cycling, no unbounded return
onto the already driven forward route) without Gazebo.

Run (lightweight: text I/O + one small numpy scene build):

    python3 src/acorn_racer_swarm/test/uturn_regression/extract_fixtures.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # test/ (so `uturn_regression` imports)

from uturn_regression import logparse, s_curve_scene  # noqa: E402

#: Server default for the main repo; override with ACORN_MAIN_REPO.
MAIN_REPO_DEFAULT = ("christmas_2026"
                     "osnabotics_hack_ws")


def _main_repo() -> Path:
    """Main osnabotics_hack_ws repo (env ``ACORN_MAIN_REPO``)."""
    return Path(os.environ.get("ACORN_MAIN_REPO", MAIN_REPO_DEFAULT))


def _worktree_root() -> Path:
    """Directory holding the opencode worktrees (env ``ACORN_WORKTREE_ROOT``).

    Default: derived from this file's location -- it lives in
    ``<worktree-parent>/<worktree>/src/acorn_racer_swarm/test/
    uturn_regression``, so the worktree parent is five levels up.
    """
    env = os.environ.get("ACORN_WORKTREE_ROOT")
    if env:
        return Path(env)
    return _HERE.parent.parent.parent.parent.parent


ROUNDDIR = (_main_repo() / "src/acorn_racer_swarm/test/results/"
            "round1_terrain_dev/logs")
POSETRAILDIR = (_worktree_root() /
                "swarm-posetrail-eval/src/acorn_racer_swarm/test/results/"
                "posetrail_eval/logs")
FIXDIR = _HERE / "fixtures"

ROUND1_NOTES = {
    950: ("round1_terrain_dev 950 m run, controller base 7443d8a, terrain "
          "S-curve stall/U-turn pathology (see report)."),
    980: ("round1_terrain_dev 980 m run, controller base 7443d8a, terrain "
          "stall/recovery cycling pathology (see report)."),
}
POSETRAIL_NOTE = ("posetrail_eval 950 m run (same seed 990001 track), "
                   "controller of the swarm-posetrail-eval worktree; same "
                   "bounded-recovery design, class-level invariants apply.")
POSETRAIL_OFFTRACK_NOTE = (
    "posetrail_eval 980 m run (seed 990004): the real Streckenverlassen "
    "(leave-the-track) case -- the robot leaves the corridor near the "
    "start and drives ~470 m across open field (side sectors open, "
    "L=R=12 m). Stand-in for the pair_r3_980 case (no separate log on "
    "the host).")



def _pick_log(logdir: Path, run: int) -> Path:
    cands = sorted(logdir.glob(f"run_{run:02d}_attempt_*.log"))
    if len(cands) != 1:
        raise SystemExit(f"expected exactly one log for run {run:02d} in "
                         f"{logdir}, found: {[c.name for c in cands]}")
    return cands[0]


def main() -> None:
    FIXDIR.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"fixtures": [], "note": (
        "Diagnostic test fixtures for the umkehr/return-on-known-forward-"
        "path regression (Paket B). Real recorded data / deterministic "
        "scenes only. Never feed to the controller as track data or seed.")}

    specs: list[tuple[str, Path, int, str]] = []
    for run in (1, 2, 3):
        specs.append((f"run_{run:02d}_950", _pick_log(ROUNDDIR, run), 950,
                      ROUND1_NOTES[950]))
    for run in (10, 11, 12):
        specs.append((f"run_{run:02d}_980", _pick_log(ROUNDDIR, run), 980,
                      ROUND1_NOTES[980]))
    for run in (1, 2):
        specs.append((f"posetrail_run_{run:02d}_950",
                      _pick_log(POSETRAILDIR, run), 950, POSETRAIL_NOTE))
    specs.append(("posetrail_run_04_980", _pick_log(POSETRAILDIR, 4), 980,
                  POSETRAIL_OFFTRACK_NOTE))

    for name, path, track_len, note in specs:
        run = logparse.parse_log(path, name=name)
        if abs(run.track_length_m - float(track_len)) > 1e-6:
            raise SystemExit(f"{name}: track length {run.track_length_m} "
                             f"!= {track_len}")
        if len(run.samples) < 100:
            raise SystemExit(f"{name}: only {len(run.samples)} samples "
                             "(log broken?)")
        data = logparse.run_to_json(run)
        data["note"] = (data["note"] + " " + note).strip()
        out = FIXDIR / f"{name}.json"
        out.write_text(json.dumps(data), encoding="utf-8")
        s = run.samples
        manifest["fixtures"].append({
            "file": f"fixtures/{name}.json",
            "source_log": str(path),
            "track_length_m": run.track_length_m,
            "track_width_m": run.track_width_m,
            "seed": run.seed,
            "n_samples": len(s),
            "duration_s": round(s[-1].t - s[0].t, 1),
            "max_rn": max(x.rn for x in s),
            "dist_end_m": round(s[-1].dist, 1),
            "pose_end": [round(s[-1].x, 2), round(s[-1].y, 2),
                          round(s[-1].yaw, 3)],
        })
        print(f"{name}: {len(s)} samples, {run.track_length_m:.0f} m, "
              f"seed {run.seed}, dur {s[-1].t - s[0].t:.0f} s, "
              f"max_rn {max(x.rn for x in s)}, "
              f"dist_end {s[-1].dist:.1f} m, "
              f"pose_end ({s[-1].x:.1f}, {s[-1].y:.1f}, {s[-1].yaw:.2f})")

    for scene in (s_curve_scene.ss_curve(), s_curve_scene.s_curve()):
        data = s_curve_scene.scene_fixture_dict(scene)
        out = FIXDIR / f"{scene.name}.json"
        out.write_text(json.dumps(data), encoding="utf-8")
        manifest["fixtures"].append({
            "file": f"fixtures/{scene.name}.json",
            "kind": "scene",
            "kappa_max": data["kappa_max"],
            "width_m": data["width_m"],
        })
        print(f"{scene.name}: kappa_max {data['kappa_max']}, "
              f"width {data['width_m']} m, length {data['length_m']} m")

    for ft in (1.0, 0.5):
        scene = s_curve_scene.dead_end(free_target=ft)
        data = s_curve_scene.dead_end_fixture_dict(scene, ft)
        out = FIXDIR / f"{scene.name}.json"
        out.write_text(json.dumps(data), encoding="utf-8")
        manifest["fixtures"].append({
            "file": f"fixtures/{scene.name}.json",
            "kind": "scene",
            "free_target_m": ft,
            "width_m": data["width_m"],
            "length_m": data["length_m"],
        })
        print(f"{scene.name}: free_target {ft} m, "
              f"width {data['width_m']} m, length {data['length_m']} m, "
              f"start_arc {scene.start_arc} m")

    (FIXDIR / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(manifest['fixtures'])} fixtures to {FIXDIR}")


if __name__ == "__main__":
    main()
