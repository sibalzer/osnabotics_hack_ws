#!/usr/bin/env python3
"""Materialise the PINNED controller code (see HARNESS_COMMIT) into a temp
harness.

The behavior-refactor characterization must record baselines against the
pinned commit -- not against the live worktree, which may carry uncommitted
or later commits.  This tool recreates the exact pinned sources via
``git show 6ac3f0a:<path>`` (a read-only git operation on this repository)
into ``test/characterization/temp/harness/`` and pins every file by its git
blob SHA-1:

    scripts/core.py             217bcf358ddc1309d1f33ac764e1415750a4eff8
    scripts/behavior.py         4c166c8a208861907d9884dde26edfedaae040e2
    scripts/racer.py            edc2df01b395d210f7a7e803bea5109ba258e0ce
    test/debug/replay_capture.py 5e34b6415d01dab953ed3891ad8a9baf12e4b2e2

The blob hashes are the identity of the git objects themselves, so the
materialised files are bit-exact by construction; the harness directory also
gets a ``manifest.txt`` with plain SHA-256 values for humans.

Rules:

* never modifies anything outside ``test/characterization/temp/`` (which is
  gitignored),
* refuses to overwrite an existing harness unless it is already hash-identical
  (use ``--force`` to re-materialise deliberately),
* refuses to run when the git history does not contain the pinned commit, so
  a reference can never be generated against the wrong code silently.

Usage (plain python3, no ROS):

    python3 test/characterization/make_harness.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

# 3e6dae6cc31f883318dfabd3695549422c1a65ee = the final wip/sheep-fix
# commit: the single-frame tier-2 latch that 486059d added was REMOVED
# (8-recording decision replay: nodrop winner -- 0 new false latches on
# the measured series, structural guarantee of a missing single-frame
# path), keeping the A2 trigger band 1.2 m + tier-1 2-consecutive-frame
# confirm + trend-keyed release tail (fast 0.3 s only when the last two
# blocking sightings show strictly growing |cy| and the last is >= 1.0
# m, else the conservative 2.5 s tail) on top of 6ac3f0a (A1 band 0.85
# m + B1 clear 2.5 s / free gate 3.5 m) and the Part-B behaviour
# refactor.  The pinned core is POST-refactor (it does
# ``from . import behavior``), so behavior.py is pinned alongside
# core.py and the replay tools load the harness through a synthetic
# package binding (see replay_reference.py) exactly like
# replay_reference_v2.py loads the live core.
HARNESS_COMMIT = "3e6dae6cc31f883318dfabd3695549422c1a65ee"

#: relpath under the package root -> expected git blob SHA-1.
PINNED_FILES = {
    "scripts/core.py": "217bcf358ddc1309d1f33ac764e1415750a4eff8",
    "scripts/behavior.py": "4c166c8a208861907d9884dde26edfedaae040e2",
    "scripts/racer.py": "edc2df01b395d210f7a7e803bea5109ba258e0ce",
    "test/debug/replay_capture.py": "5e34b6415d01dab953ed3891ad8a9baf12e4b2e2",
}

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parents[1]            # acorn_racer_swarm/
_REPO_ROOT = _PKG.parents[1]       # worktree root (owns the git history)
HARNESS_DIR = _HERE / "temp" / "harness"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo_root), *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("git %s failed: %s"
                           % (" ".join(args), r.stderr.strip()))
    return r.stdout


def _blob_sha1(repo_root: Path, data: bytes) -> str:
    r = subprocess.run(["git", "-C", str(repo_root), "hash-object", "--stdin"],
                       input=data, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git hash-object failed")
    return r.stdout.decode().strip()


def _lock(timeout_s: float = 120.0):
    """Exclusive materialisation lock (concurrent characterization runs)."""
    import fcntl
    import time
    lock_path = _HERE / "temp" / "harness.lock"
    # The lock file lives in temp/, which a fresh clone does not have yet
    # (it is gitignored and materialised by this very tool): create the
    # parent directory before opening the lock, or os.open raises
    # FileNotFoundError on a pristine checkout.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    t0 = time.monotonic()
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BlockingIOError:
        while time.monotonic() - t0 < timeout_s:
            time.sleep(0.1)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                break
            except BlockingIOError:
                continue
        else:
            os.close(fd)
            raise RuntimeError(
                "could not acquire the harness lock within %.0f s" % timeout_s)
    return fd


def materialize(*, force: bool = False) -> Path:
    """Create (or verify) the temp harness; returns the harness directory."""
    lock_fd = _lock()
    try:
        return _materialize_locked(force=force)
    finally:
        os.close(lock_fd)


def _materialize_locked(*, force: bool = False) -> Path:
    # The pinned commit must exist in this repository's history.
    _git(_REPO_ROOT, "cat-file", "-e", HARNESS_COMMIT + "^{commit}")
    for rel, want in PINNED_FILES.items():
        blob = _git(_REPO_ROOT, "rev-parse",
                    HARNESS_COMMIT + ":src/acorn_racer_swarm/" + rel).strip()
        if blob != want:
            raise RuntimeError(
                "pin drift: git rev-parse %s:%s = %s != pinned %s"
                % (HARNESS_COMMIT, rel, blob, want))
        # Read the blob object's bytes verbatim (exact content by
        # construction) and re-derive its identity as a plumbing self-check.
        r = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "cat-file", "blob", blob],
            capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("git cat-file blob %s failed" % blob)
        want_bytes = r.stdout
        if _blob_sha1(_REPO_ROOT, want_bytes) != want:
            raise RuntimeError(
                "git plumbing inconsistency for %s "
                "(cat-file != rev-parse)" % rel)
        target = HARNESS_DIR / rel
        if target.is_file() and _sha256_git(target.read_bytes()) == want:
            continue  # already materialised and bit-identical
        if target.is_file() and not force:
            raise RuntimeError(
                "harness file %s differs from the pinned blob and --force "
                "was not given (re-materialise deliberately)" % target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(want_bytes)
        check = _sha256_git(target.read_bytes())
        if check != want:
            raise RuntimeError(
                "materialised %s has blob %s != pinned %s"
                % (target, check, want))
    manifest_lines = ["harness commit: %s" % HARNESS_COMMIT]
    for rel in PINNED_FILES:
        target = HARNESS_DIR / rel
        if not target.is_file():
            raise RuntimeError("harness incomplete: %s missing" % target)
        manifest_lines.append(
            "%s  blob:%s  %s"
            % (_sha256(target.read_bytes()), PINNED_FILES[rel],
               target.relative_to(HARNESS_DIR)))
    (HARNESS_DIR / "manifest.txt").write_text("\n".join(manifest_lines) + "\n")
    return HARNESS_DIR


def _sha256_git(data: bytes) -> str:
    return _blob_sha1(_REPO_ROOT, data)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    force = "--force" in argv
    try:
        d = materialize(force=force)
    except RuntimeError as exc:
        print("FAIL: %s" % exc)
        return 1
    print("harness ready: %s (commit %s, %d files pinned)"
          % (d, HARNESS_COMMIT, len(PINNED_FILES)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
