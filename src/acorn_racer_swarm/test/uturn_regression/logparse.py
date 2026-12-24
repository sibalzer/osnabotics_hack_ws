#!/usr/bin/env python3
"""Parser for the 1 Hz controller debug lines in evaluation logs.

The swarm racer (``scripts/racer.py``, base 7443d8a) logs one throttled
debug line per second while driving:

    [racer.py-8] [INFO] [<sec.nsec>] [acorn_racer_swarm]: cmd=(v, w)
        pose=(x, y, yaw) dbg n=.. L=.. R=.. k=.. kc=.. free=.. v=.. w=..
        gs=.. shw=.. shsw=.. shc=.. shb=.. rec=.. rn=.. rhold=.. rb=..
        rc=.. roy=.. esc=.. escx=.. shd=.. dist=<path_distance>

``pose`` is the planar odometry ``(x, y, yaw)`` (racer.py keeps
``self.pose = np.zeros(3)  # x, y, yaw``); ``dist`` is the controller's
accumulated odometry path length.  Only lines that contain ``dbg n=``
are parsed -- the track summary header (``max_turn=272.3 deg`` etc.)
contains ``rn=``/``rn``-looking substrings and must NOT be matched.

This module is read-only w.r.t. its input: it never modifies the logs.
The extracted sequences are the real recorded pose/time/command history of
the OLD controller (base 7443d8a) and are used as regression fixtures
for the umkehr/return-on-known-forward-path pathology on the 950/980 m
terrain runs.  The fixtures are diagnostic data for this test suite only
-- they must never be fed to the controller as track data or seeds.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

#: One controller debug sample: t (s, relative to first sample), pose (x,
#: y, yaw in rad), commanded (v, w), recovery-state flags as seen in the
#: log (rec/reverse active, rn/recovery count, rhold, rb, esc), L/R (m, nearest left/right side-sector obstacle; max_range when the sector is empty), the
#: planner's free lookahead (m) and the controller odom distance (m).
@dataclass
class DbgSample:
    t: float
    x: float
    y: float
    yaw: float
    v: float
    w: float
    rec: int
    rn: int
    rhold: int
    rb: int
    esc: int
    L: float
    R: float
    free: float
    dist: float


@dataclass
class RunLog:
    """A single evaluation run's controller debug time series."""

    name: str
    source_log: str
    track_length_m: float
    track_width_m: float
    seed: int
    samples: list[DbgSample] = field(default_factory=list)

    @property
    def t0(self) -> float:
        return self.samples[0].t if self.samples else 0.0


_DBG_RE = re.compile(
    r"\[racer\.py-8\] \[INFO\] \[(\d+\.\d+)\] \[acorn_racer_swarm\]: "
    r"cmd=\((-?\d+\.\d+), (-?\d+\.\d+)\) "
    r"pose=\((-?\d+\.\d+), (-?\d+\.\d+), (-?\d+\.\d+)\) "
    r"dbg n=(\S+) L=(\S+) R=(\S+) k=(\S+) kc=(\S+) free=(\S+) "
    r"v=(\S+) w=(\S+) gs=(\S+) shw=(\S+) shsw=(\S+) shc=(\S+) shb=(\S+) "
    r"rec=(\S+) rn=(\S+) rhold=(\S+) rb=(\S+) rc=(\S+) roy=(\S+) "
    r"esc=(\S+) escx=(\S+) shd=(\S+) dist=(\d+\.\d+)"
)
_TRACK_RE = re.compile(
    r"Race track: (\d+(?:\.\d+)?) m x (\d+(?:\.\d+)?) m, seed (\d+)"
)


def _num(tok: str) -> float:
    """Parse a debug field: '-' means the field was unset (0.0)."""
    if tok in ("-", ""):
        return 0.0
    return float(tok)


def parse_log(path: str | Path, name: str | None = None) -> RunLog:
    """Extract the controller debug time series from one run log.

    Returns an empty ``samples`` list (not an exception) for logs without
    any ``dbg n=`` line so a missing/broken log fails loudly in the test
    via the sample-count assertion instead of a parse error.
    """
    path = Path(path)
    track = _TRACK_RE.search(path.read_text(encoding="utf-8", errors="replace"))
    if track is None:
        raise ValueError(f"no 'Race track:' header in {path}")
    log = RunLog(
        name=name or path.stem,
        source_log=str(path),
        track_length_m=float(track.group(1)),
        track_width_m=float(track.group(2)),
        seed=int(track.group(3)),
    )
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "dbg n=" in line:
                lines.append(line)
    t0: float | None = None
    for line in lines:
        m = _DBG_RE.search(line)
        if m is None:
            continue
        raw_t = float(m.group(1))
        if t0 is None:
            t0 = raw_t
        g = m.groups()
        # g[0]=time g[1]=cmd v g[2]=cmd w g[3..5]=pose x/y/yaw
        # g[11]=free g[19]=rec g[20]=rn g[21]=rhold g[22]=rb
        # g[25]=esc g[28]=dist
        log.samples.append(DbgSample(
            t=round(raw_t - t0, 3),
            x=float(g[3]), y=float(g[4]), yaw=float(g[5]),
            v=float(g[1]), w=float(g[2]),
            rec=int(_num(g[19])), rn=int(_num(g[20])),
            rhold=int(_num(g[21])), rb=int(_num(g[22])),
            esc=int(_num(g[25])), L=_num(g[7]), R=_num(g[8]),
            free=_num(g[11]),
            dist=float(g[28]),
        ))
    return log


def samples_to_records(run: RunLog) -> list[list[float]]:
    """Compact rows for JSON fixtures: [t, x, y, yaw, v, w, rec, rn,
    rhold, rb, esc, L, R, free, dist]."""
    return [
        [s.t, s.x, s.y, s.yaw, s.v, s.w, s.rec, s.rn, s.rhold, s.rb,
         s.esc, s.L, s.R, s.free, s.dist]
        for s in run.samples
    ]


def run_to_json(run: RunLog) -> dict:
    """Serialize a parsed run for storage as a fixture (diagnostic data)."""
    return {
        "name": run.name,
        "source_log": run.source_log,
        "track_length_m": run.track_length_m,
        "track_width_m": run.track_width_m,
        "seed": run.seed,
        "note": ("Extracted recorded pose/time/command history of the OLD "
                 "controller (base 7443d8a). Diagnostic test fixture only; "
                 "never feed to the controller as track data or seed."),
        "samples": samples_to_records(run),
    }


def load_fixture(path: str | Path) -> RunLog:
    """Load a fixture JSON back into a :class:`RunLog`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    run = RunLog(
        name=data["name"],
        source_log=data["source_log"],
        track_length_m=data["track_length_m"],
        track_width_m=data["track_width_m"],
        seed=data["seed"],
    )
    for row in data["samples"]:
        run.samples.append(DbgSample(*row))
    return run


def iter_fixture_dir(dirpath: str | Path) -> Iterator[tuple[str, RunLog]]:
    """Yield (stem, RunLog) for every ``*.json`` fixture in a directory."""
    for p in sorted(Path(dirpath).glob("*.json")):
        run = load_fixture(p)
        yield p.stem, run
