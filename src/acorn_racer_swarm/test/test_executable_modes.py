#!/usr/bin/env python3
"""Linux packaging checks: executable bits for install(PROGRAMS) and LF endings.

Runs standalone with plain Python (no ROS/Gazebo) from any cwd.
"""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PKG = Path(__file__).resolve().parents[1]


def installed_programs():
    text = (PKG / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"install\(PROGRAMS\s+(.*?)\s+DESTINATION", text,
                      re.DOTALL)
    if not match:
        return []
    out = []
    for line in match.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


class PackagingTests(unittest.TestCase):
    def test_install_programs_have_git_and_fs_executable_bits(self):
        files = installed_programs()
        self.assertTrue(files, "CMakeLists.txt must declare install(PROGRAMS)")
        self.assertIn("scripts/racer.py", files)
        for rel in files:
            path = PKG / rel
            self.assertTrue(path.is_file(), "missing installed script %s" % rel)
            self.assertTrue(
                os.access(path, os.X_OK),
                "filesystem execute bit missing for %s" % rel)
            tracked = subprocess.check_output(
                ["git", "-C", str(REPO), "ls-files", "-s",
                 "src/acorn_racer_swarm/" + rel],
                text=True).strip()
            self.assertTrue(tracked, "not tracked in git: %s" % rel)
            mode = tracked.split()[0]
            self.assertEqual(
                mode, "100755",
                "git mode is %s, expected 100755 (Linux symlink-install "
                "executable script) for %s" % (mode, rel))

    def test_scripts_and_launch_use_lf_line_endings(self):
        roots = [PKG / "scripts", PKG / "launch", PKG / "config"]
        checked = 0
        for root in roots:
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in (
                        ".py", ".sh", ".yaml", ".yml", ".txt", ".md",
                        ".rviz", ".xml", ".json"):
                    continue
                data = path.read_bytes()
                checked += 1
                self.assertNotIn(
                    b"\r\n", data,
                    "CRLF line endings in %s" % path.relative_to(PKG))
                self.assertNotIn(
                    b"\r", data.replace(b"\r\n", b""),
                    "bare CR in %s" % path.relative_to(PKG))
        self.assertGreater(checked, 0, "no text scripts/config were checked")


if __name__ == "__main__":
    unittest.main()
