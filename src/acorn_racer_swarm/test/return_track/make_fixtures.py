#!/usr/bin/env python3
"""Regenerate the real-log breakout fixtures in ``test/return_track/fixtures/``.

Self-contained vendored copy of the fixture generator used to build the
ReturnTrackGuard test corpus (schema ``acorn-racer-swarm.return-fixtures.v1``).
Read-only over a results tree; writes JSON fixtures (frames copied verbatim
from the 1-Hz debug logs) plus a manifest with provenance hashes.  No
GT/track/seed knowledge is embedded in controller inputs; seed/track come
from the run cfg metadata and are provenance only.

Fixture file names are neutral (``fxNN_run_MM.json``, NN = position in
``CASES``); the source series/run/seed provenance of each file is recorded
only in the manifest values and in the per-fixture meta blocks.

The log parser below is the minimal ``parse_line``/``parse_file`` subset
vendored from the repo's log tooling; it understands the 1-Hz controller
debug log line format::

    [ts] ... cmd=(v, w) pose=(x, y, yaw) dbg <key=value tokens...>

Usage (from a machine with the source results tree)::

    python3 make_fixtures.py --results-root /path/to/results --out fixtures
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

CLEAR = 12.0  # '-' empty-sector sentinel for L/R
RLIM = 4.5  # rowok "clear" side distance (m); must equal the controller threshold

# (role, series, run) -- the fixture file written for a case is
# ``fx{index}_run_{run}.json`` (index = 1-based position in this list).
CASES = [
    ("cand_base", "series_65a00", 86),
    ("cand_base", "series_65a00", 48),
    ("cand_r2", "series_e25b3", 14),
    ("cand_r2", "series_e25b3", 48),
    ("v06_base", "series_e70b0", 48),
    ("v06_r2", "series_2498a", 91),
    ("v06_loop", "series_0a3eb", 12),
    ("v06_loop", "series_0a3eb", 25),
    ("v06_loop_r2", "series_8d820", 1),
    ("v06_loop_r2", "series_8d820", 9),
    ("v06_loop_r2", "series_8d820", 25),
    ("v07_b6a", "series_801ac", 25),
    ("v06_sheep_lineage", "series_85c09", 35),
]

LINE_RE = re.compile(
    r"\[(?P<ts>\d+\.\d+)\].*?cmd=\((?P<v>-?[\d.]+), (?P<w>-?[\d.]+)\) "
    r"pose=\((?P<px>-?[\d.]+), (?P<py>-?[\d.]+), (?P<pz>-?[\d.]+)\) dbg (?P<dbg>.*)$"
)
TOKEN_RE = re.compile(r"(\w+)=(\S+)")


def parse_line(line):
    """Parse one 1-Hz debug log line; None when the format does not match."""
    m = LINE_RE.search(line)
    if not m:
        return None
    d = m.groupdict()
    rest = d.pop("dbg")
    tok = dict(TOKEN_RE.findall(rest))
    fr = {
        "ts": float(d["ts"]),
        "cmd_v": float(d["v"]),
        "cmd_w": float(d["w"]),
        "x": float(d["px"]),
        "y": float(d["py"]),
        "yaw": float(d["pz"]),
        "tokens": tok,
    }

    def num(k, default=None, cast=float):
        if k in tok:
            try:
                return cast(tok[k])
            except Exception:
                return default
        return default

    fr["dist"] = num("dist", 0.0)
    fr["n"] = num("n", None, int)
    fr["L"] = None if tok.get("L", "-") == "-" else float(tok["L"])
    fr["R"] = None if tok.get("R", "-") == "-" else float(tok["R"])
    fr["k"] = num("k")
    fr["kc"] = num("kc")
    fr["free"] = num("free")
    fr["shw"] = num("shw", None, int)
    fr["rec"] = num("rec", None, int)
    fr["rn"] = num("rn", None, int)
    fr["rhold"] = num("rhold", None, int)
    fr["rb"] = num("rb", None, int)
    fr["rc"] = num("rc")
    fr["roy"] = num("roy", None, int)
    fr["esc"] = num("esc", None, int)
    fr["escx"] = num("escx", None, int)
    fr["gg"] = num("gg", None, int)
    fr["mr"] = num("mr", None, int)
    fr["sg"] = num("sg", None, int)
    fr["rowok"] = num("rowok", None, int)
    fr["lost"] = num("lost", None, int)
    fr["ret"] = num("ret", None, int)
    fr["cb"] = num("cb", None, int)
    fr["sd"] = num("sd", None, int)
    fr["has_guard"] = ("rowok" in tok and "lost" in tok)
    return fr


def parse_file(path):
    """Parse every debug log line of one 1-Hz controller log."""
    frames = []
    with open(path, errors="replace") as fh:
        for line in fh:
            if "cmd=(" not in line:
                continue
            fr = parse_line(line)
            if fr:
                frames.append(fr)
    return frames


# K1 single-frame both-clear transient (candidate r2 run_91, log frame 66,
# t_log 70.4 s: L = R = 12.0, n = 1643, sd = 1).  One logged frame only;
# on the 10 Hz test grid the both-clear window is shorter than
# ``ReturnTrackGuard.lost_confirm_s`` (1.0 s), so the guard must NOT
# trigger.  This is the evidence that motivated the 1.0 s confirmation
# instead of a 1-frame trigger.  Cut frames [62, 70] of the source log.
TRANSIENT = ("series_e25b3", 91, 62, 70)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_meta(root, series, n):
    cfgp = root / series / "cfg" / f"run_{n:02d}.json"
    seed = track = None
    if cfgp.exists():
        d = json.load(open(cfgp))
        r = d.get("runs", [{}])[0]
        seed = r.get("seed")
        track = r.get("track_length")
    rj = root / series / f"run_{n:02d}" / "run_1.json"
    j = json.load(open(rj)) if rj.exists() else {}
    return seed, track, j


def make_fixture(root, role, series, n):
    logp = root / series / "logs" / f"run_{n:02d}_a1.log"
    fr = parse_file(logp)
    seed, track, j = load_meta(root, series, n)
    # first both-clear qualifying frame (F) and last rowok=1 before F
    F = None
    for i, f in enumerate(fr):
        if (
            f["cb"] == 0
            and abs(f["cmd_v"]) > 0.05
            and f["rowok"] == 0
            and (CLEAR if f["L"] is None else float(f["L"])) > RLIM
            and (CLEAR if f["R"] is None else float(f["R"])) > RLIM
        ):
            F = i
            break
    assert F is not None, (series, n)
    last1 = next((i for i in range(F, -1, -1) if fr[i]["rowok"] == 1), None)
    frames = []
    for f in fr:
        frames.append(
            {
                "t": f["ts"],
                "pose": [f["x"], f["y"], f["yaw"]],
                "cmd": [f["cmd_v"], f["cmd_w"]],
                "L": f["L"],
                "R": f["R"],
                "n": f["n"],
                "free": f["free"],
                "k": f["k"],
                "kc": f["kc"],
                "dist": f["dist"],
                "rowok": f["rowok"],
                "lost": f["lost"],
                "ret": f["ret"],
                "cb": f["cb"],
                "sd": f["sd"],
                "gg": f["gg"],
                "mr": f["mr"],
                "sg": f["sg"],
                "shw": f["shw"],
                "rec": f["rec"],
                "rn": f["rn"],
                "rhold": f["rhold"],
                "rb": f["rb"],
                "rc": f["rc"],
                "roy": f["roy"],
                "esc": f["esc"],
                "escx": f["escx"],
            }
        )
    meta = {
        "label": f"{series}:run_{n:02d}",
        "role": role,
        "series": series,
        "run": n,
        "seed": seed,
        "track_length": track,
        "score": j.get("score"),
        "progress": j.get("progress_m"),
        "source": f"{series}/logs/run_{n:02d}_a1.log",
        "source_sha256": sha256(logp),
        "n_frames": len(fr),
        "first_bothclear_i": F,
        "last_rowok1_i": last1,
        "first_bothclear_t_log": round(fr[F]["ts"] - fr[0]["ts"], 1),
        "last_rowok1_pose": (
            [fr[last1]["x"], fr[last1]["y"], fr[last1]["yaw"]]
            if last1 is not None
            else None
        ),
        "back_dist_m": (
            round(fr[F]["dist"] - fr[last1]["dist"], 1)
            if last1 is not None
            else None
        ),
        "rowok1_after_F": sum(1 for f in fr[F:] if f["rowok"] == 1),
        "note": "Full 1-Hz controller debug log frames copied verbatim; t = log "
        "timestamp; L/R null = '-' empty-sector sentinel; provenance only.",
    }
    return meta, frames


def make_transient_window(root):
    """Cut the K1 single-frame both-clear transient window (see TRANSIENT).

    Same read-only contract as :func:`make_fixture`; the window is a small
    frame slice of one source log around the single both-clear frame, with
    provenance pins so the test can verify the transient really is
    single-frame (one logged frame, the C-window on the 10 Hz grid shorter
    than the 1.0 s confirmation)."""
    series, n, i0, i1 = TRANSIENT
    logp = root / series / "logs" / f"run_{n:02d}_a1.log"
    fr = parse_file(logp)
    seed, track, _j = load_meta(root, series, n)
    t0 = fr[0]["ts"]
    frames = []
    for f in fr[i0:i1 + 1]:
        frames.append(
            {
                "t": f["ts"],
                "pose": [f["x"], f["y"], f["yaw"]],
                "cmd": [f["cmd_v"], f["cmd_w"]],
                "L": f["L"],
                "R": f["R"],
                "n": f["n"],
                "free": f["free"],
                "k": f["k"],
                "kc": f["kc"],
                "dist": f["dist"],
                "rowok": f["rowok"],
                "lost": f["lost"],
                "ret": f["ret"],
                "cb": f["cb"],
                "sd": f["sd"],
                "gg": f["gg"],
                "mr": f["mr"],
                "sg": f["sg"],
                "shw": f["shw"],
                "rec": f["rec"],
                "rn": f["rn"],
                "rhold": f["rhold"],
                "rb": f["rb"],
                "rc": f["rc"],
                "roy": f["roy"],
                "esc": f["esc"],
                "escx": f["escx"],
            }
        )
    # The single K1 both-clear frame inside the window: cb=0, rowok=0,
    # sd=1, moving, both side sectors clear beyond RLIM ('-' = 12).
    tf_idx = next(
        i for i in range(i0, i1 + 1)
        if fr[i]["cb"] == 0 and fr[i]["rowok"] == 0 and fr[i]["sd"] == 1
        and abs(fr[i]["cmd_v"]) > 0.05
        and (CLEAR if fr[i]["L"] is None else fr[i]["L"]) > RLIM
        and (CLEAR if fr[i]["R"] is None else fr[i]["R"]) > RLIM
    )
    ti = tf_idx - i0  # index within the window
    tf = fr[tf_idx]
    last1 = next((i for i in range(i0, -1, -1) if fr[i]["rowok"] == 1),
                 None)
    meta = {
        "schema": "acorn-racer-swarm.return-fixtures.v1",
        "label": f"{series}:run_{n:02d} (K1 transient window)",
        "kind": "transient_window",
        "role": "k1_single_frame_transient",
        "series": series,
        "run": n,
        "seed": seed,
        "track_length": track,
        "source": f"{series}/logs/run_{n:02d}_a1.log",
        "source_sha256": sha256(logp),
        "window_frames": [i0, i1],
        "transient_i": ti,
        "transient_pins": {
            "t_log": round(tf["ts"] - t0, 1),
            "L": tf["L"],
            "R": tf["R"],
            "n": tf["n"],
            "rowok": tf["rowok"],
            "cb": tf["cb"],
            "sd": tf["sd"],
            "cmd": [tf["cmd_v"], tf["cmd_w"]],
            "pose": [tf["x"], tf["y"], tf["yaw"]],
            "dist": tf["dist"],
        },
        "last_rowok1_i": last1,
        "last_rowok1_pose": (
            [fr[last1]["x"], fr[last1]["y"], fr[last1]["yaw"]]
            if last1 is not None else None
        ),
        "note": ("K1 single-frame both-clear transient (one 1-Hz logged "
                  "frame; L/R interpolate away from 12.0 to the neighbouring "
                  "frames' values, so the both-clear C-window on the 10 Hz "
                  "grid is shorter than the 1.0 s confirmation and the "
                  "guard must not trigger). Provenance only."),
    }
    return meta, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--transient-out", default=None,
                    help="also write the K1 transient window JSON to this path")
    a = ap.parse_args()
    root = Path(a.results_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "acorn-racer-swarm.return-fixtures.v1",
        "source_root": str(root),
        "fixtures": {},
    }
    for idx, (role, series, n) in enumerate(CASES, start=1):
        meta, frames = make_fixture(root, role, series, n)
        name = f"fx{idx:02d}_run_{n:02d}.json"
        (out / name).write_text(json.dumps({"meta": meta, "frames": frames}, separators=(",", ":")))
        manifest["fixtures"][name] = {
            k: meta[k]
            for k in (
                "label",
                "role",
                "series",
                "run",
                "seed",
                "track_length",
                "source",
                "source_sha256",
                "n_frames",
                "first_bothclear_i",
                "first_bothclear_t_log",
                "last_rowok1_i",
                "back_dist_m",
                "rowok1_after_F",
            )
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", len(CASES), "fixtures to", out)
    if a.transient_out:
        tmeta, tframes = make_transient_window(root)
        Path(a.transient_out).write_text(json.dumps(
            {"meta": tmeta, "frames": tframes}, separators=(",", ":")))
        print("wrote transient window to", a.transient_out)


if __name__ == "__main__":
    main()
