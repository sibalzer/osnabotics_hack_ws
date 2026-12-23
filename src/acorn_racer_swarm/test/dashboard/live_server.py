#!/usr/bin/env python3
"""Continuously rebuild the dashboard and serve it on localhost.

Dev-only script. Launches no simulation; it only reads run reports, Racer logs
and raw sensor captures and writes artifacts under test/dashboard/.

In addition to the static dashboard it serves the spectator MJPEG frames that
``live/frames/latest.jpg`` holds (written by test/dashboard/frame_writer.py
inside the read-only gzlive2 spectator container started by
test/dashboard/live_gazebo.sh):

  /stream.mjpg    multipart/x-mixed-replace MJPEG for <img>
  /snapshot.jpg   single latest frame (image/jpeg)

Stream test knob: ``--stream on|off|auto`` or ACORN_DASH_LIVE_STREAM=0|1.
  on    always stream (204 while no frames exist)
  off   always answer /stream.mjpg with 204
  auto  stream only while the frame state is live/stale, 204 while idle
Default is the env var (ACORN_DASH_LIVE_STREAM, "1" = on), else "on".

ACORN_DASH_SCREENSHOT=0 disables the periodic Edge headless screenshot.
"""
from __future__ import annotations

import argparse
import hashlib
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

LATEST = build_dashboard.FRAMES_DIR / "latest.jpg"
STREAM_MODE = "on"  # set in main() before the server starts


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

    # -- MJPEG endpoints --------------------------------------------------
    def _frame_key(self) -> tuple | None:
        """(mtime_ns, size, sha1) of the latest frame, or None."""
        try:
            st = LATEST.stat()
        except OSError:
            return None
        try:
            data = LATEST.read_bytes()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, hashlib.sha1(data).hexdigest())

    def _stream_state(self) -> str:
        try:
            return build_dashboard._stream_state().get("state", "idle")
        except Exception:
            return "idle"

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/stream.mjpg", "/stream"):
            self._handle_stream()
            return
        if path in ("/snapshot.jpg", "/frame.jpg"):
            self._handle_snapshot()
            return
        super().do_GET()

    def _handle_stream(self):
        if STREAM_MODE == "off":
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        last_key = None
        try:
            while True:
                if STREAM_MODE == "auto" and self._stream_state() in ("idle", "disabled"):
                    break  # idle: close the connection; the browser shows the placeholder
                key = self._frame_key()
                if key is not None and key != last_key:
                    try:
                        frame = LATEST.read_bytes()
                    except OSError:
                        frame = None
                    if frame:
                        try:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(
                                f"Content-Length: {len(frame)}\r\n\r\n".encode())
                            self.wfile.write(frame + b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                        last_key = key
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_snapshot(self):
        try:
            frame = LATEST.read_bytes()
        except OSError:
            self.send_response(404)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.end_headers()
        try:
            self.wfile.write(frame)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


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
        f"--window-size=1600,7200", "--force-device-scale-factor=1",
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


def _stream_line(st: dict) -> str:
    c = st["counts"]
    by_ctrl = c.get("runs_by_controller", {})
    best_s = (st.get("best_run", {}).get("swarm") or {}).get("score")
    wr = st.get("live", {}).get("weighted_run")
    stream = st.get("gazebo_stream", {}).get("state")
    return (f"built: runs={c['runs']} swarm={by_ctrl.get('swarm')} "
            f"template={by_ctrl.get('template')} clean={c['clean_runs']} "
            f"penalized={c['penalized_runs']} failed_attempts={c['failed_attempts']} "
            f"best_swarm={best_s} weighted={wr.get('label') if wr else '-'} "
            f"stream={stream} anim={len(st.get('animations', []))} "
            f"errors={len(st.get('errors', {}))}")


def updater() -> None:
    while True:
        try:
            st = build_dashboard.build()
            log(_stream_line(st))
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


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", choices=("on", "off", "auto"), default=None,
                        help="MJPEG stream test knob (default: ACORN_DASH_LIVE_STREAM "
                             "env var, else on)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    global STREAM_MODE
    args = parse_args(argv)
    env = os.environ.get("ACORN_DASH_LIVE_STREAM", "1").strip()
    STREAM_MODE = args.stream or ("off" if env == "0" else ("auto" if env == "auto" else "on"))
    os.environ["ACORN_DASH_LIVE_STREAM"] = "0" if STREAM_MODE == "off" else "1"

    build_dashboard.ASSETS.mkdir(parents=True, exist_ok=True)
    build_dashboard.SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    build_dashboard.FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    try:
        st = build_dashboard.build()
        log(f"initial build: {_stream_line(st)}")
    except Exception:
        log("initial build failed:\n" + traceback.format_exc())
    threading.Thread(target=updater, name="dashboard-updater", daemon=True).start()
    if os.environ.get("ACORN_DASH_SCREENSHOT", "1").strip() != "0":
        threading.Thread(target=screenshot_loop, name="dashboard-screenshot",
                         daemon=True).start()
    else:
        log("screenshot loop disabled (ACORN_DASH_SCREENSHOT=0)")
    handler = partial(QuietHandler, directory=str(HERE))
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    httpd.daemon_threads = True
    log(f"serving {HERE} at http://127.0.0.1:{PORT}/ "
        f"(refresh every {UPDATE_SECONDS:.0f}s, stream knob={STREAM_MODE})")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log("stopping dashboard server")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
