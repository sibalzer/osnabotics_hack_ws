#!/usr/bin/env python3
"""Continuously rebuild the dashboard and serve it on localhost.

Dev-only script. Launches no simulation; it only reads run reports, Racer logs
and raw sensor captures and writes artifacts under test/dashboard/.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_dashboard  # noqa: E402

PORT = int(os.environ.get("ACORN_DASH_PORT", "8777"))
UPDATE_SECONDS = max(2.0, float(os.environ.get("ACORN_DASH_UPDATE", "5")))
SHOT_SECONDS = max(10.0, float(os.environ.get("ACORN_DASH_SHOT_EVERY", "30")))
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]
SHOT = HERE / "screenshots" / "dashboard_latest.png"
EDGE_PROFILE = Path(tempfile.gettempdir()) / "acorn_dash_edge_profile"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class QuietHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Never let a browser keep stale app.js/style.css/status.json across updates.
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, fmt, *args):
        # only log errors to keep the log file small during long test runs
        if str(args[-1] if args else "")[:1] in ("4", "5"):
            log("http " + fmt % args)


def _edge_exe() -> Path | None:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    return None


def capture_screenshot() -> bool:
    edge = _edge_exe()
    if edge is None:
        log("screenshot skipped: no Edge/Chrome found")
        return False
    SHOT.parent.mkdir(parents=True, exist_ok=True)
    EDGE_PROFILE.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{PORT}/"
    cmd = [
        str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--disable-extensions",
        f"--user-data-dir={EDGE_PROFILE}",
        f"--window-size=1600,6200", "--force-device-scale-factor=1",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=5000",
        f"--screenshot={SHOT}", url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=35)
        if SHOT.exists() and SHOT.stat().st_size > 3000:
            log(f"screenshot saved ({SHOT.stat().st_size} bytes)")
            return True
        log(f"screenshot failed rc={proc.returncode}: {proc.stderr[-300:]!r}")
    except Exception as exc:
        log(f"screenshot exception: {exc!r}")
    return False


def updater() -> None:
    while True:
        try:
            st = build_dashboard.build()
            c = st["counts"]
            gz = int(bool(st.get("gazebo_stream", {}).get("active")))
            log(f"built: runs={c['runs']} clean={c['clean_runs']} logs={c['logs']} "
                f"live={len(st.get('live', {}).get('logs', []))} gz={gz} "
                f"best={c['best_score']} latest={c['latest_score']} "
                f"anim={len(st.get('animations', []))} "
                f"errors={len(st.get('errors', {}))}")
        except Exception:
            log("build failed:\n" + traceback.format_exc())
        time.sleep(UPDATE_SECONDS)


def screenshot_loop() -> None:
    time.sleep(min(8.0, UPDATE_SECONDS * 1.5))
    last = 0.0
    while True:
        now = time.time()
        if now - last >= SHOT_SECONDS:
            if capture_screenshot():
                last = now
            else:
                # try again sooner on failure but don't spin
                last = now - SHOT_SECONDS + 10.0
        time.sleep(2.0)


def main() -> int:
    build_dashboard.ASSETS.mkdir(parents=True, exist_ok=True)
    build_dashboard.SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    try:
        st = build_dashboard.build()
        log(f"initial build runs={st['counts']['runs']} logs={st['counts']['logs']}")
    except Exception:
        log("initial build failed:\n" + traceback.format_exc())
    threading.Thread(target=updater, name="dashboard-updater", daemon=True).start()
    threading.Thread(target=screenshot_loop, name="dashboard-screenshot", daemon=True).start()
    handler = partial(QuietHandler, directory=str(HERE))
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    log(f"serving {HERE} at http://127.0.0.1:{PORT}/ (refresh every {UPDATE_SECONDS:.0f}s)")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log("stopping dashboard server")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
