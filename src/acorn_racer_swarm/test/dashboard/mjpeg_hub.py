#!/usr/bin/env python3
"""LEGACY — kept for reference only (the old in-container MJPEG relay).

Replaced: the dashboard now streams the host-side way — frame_writer.py
(in the gzlive2 spectator container) writes live/frames/latest.jpg and the
host's live_server.py serves /stream.mjpg as true multipart MJPEG.  The
frame parser (FFD8/FFD9) and multipart writer here were ported into those
two files.  Do not use for the live viewer.

Original docstring below.
"""
# Dev-only MJPEG relay for live Gazebo frames.
#
# Runs inside the ``osnabotics_hack_ws:gzlive2`` container: spawns ffmpeg X11
# capture from the Xvfb screen, parses JPEG frames and serves:
#   - /stream.mjpg   multipart/x-mixed-replace live stream (for <img>)
#   - /snapshot.jpg  latest frame
#   - /            tiny status page
#
# Writes an info file every ~0.5 s so build_dashboard.py can show LIVE/IDLE.
# It never touches the controller or simulator topics.
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Hub:
    def __init__(self, status_file: Path | None):
        self.latest: bytes | None = None
        self.version = 0
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.status_file = status_file
        self._last_write = 0.0

    def publish(self, frame: bytes) -> None:
        with self.cond:
            self.latest = frame
            self.version += 1
            self.cond.notify_all()
        now = time.time()
        if self.status_file is not None and now - self._last_write >= 0.5:
            self._last_write = now
            try:
                tmp = self.status_file.with_suffix(self.status_file.suffix + ".tmp")
                tmp.write_text(
                    f"active=1\nframes={self.version}\n"
                    f"last_update={time.strftime('%Y-%m-%d %H:%M:%S')}\n",
                    encoding="utf-8",
                )
                tmp.replace(self.status_file)
            except OSError:
                pass

    def wait_frame(self, last_version: int, timeout: float = 0.25) -> tuple[int, bytes | None]:
        with self.cond:
            if self.version == last_version:
                self.cond.wait(timeout=timeout)
            return self.version, self.latest


class Handler(BaseHTTPRequestHandler):
    hub: Hub = None  # set in main

    def log_message(self, fmt, *args):
        return

    def _headers(self, ctype: str, extra: dict[str, str] | None = None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        hub = self.hub
        path = self.path.split("?", 1)[0]
        if path in ("/stream.mjpg", "/stream", "/"):
            self._headers(
                "multipart/x-mixed-replace; boundary=frame",
                {"Connection": "close"},
            )
            last = -1
            while True:
                ver, frame = hub.wait_frame(last, timeout=0.25)
                if frame is None:
                    continue
                last = ver
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame + b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
            return
        if path in ("/snapshot.jpg", "/frame.jpg"):
            frame = hub.latest
            if frame is None:
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self._headers("image/jpeg")
            try:
                self.wfile.write(frame)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        body = (
            "<html><body><h1>Gazebo live MJPEG</h1>"
            "<p><a href='/stream.mjpg'>stream.mjpg</a> | "
            "<a href='/snapshot.jpg'>snapshot.jpg</a></p></body></html>"
        ).encode()
        self._headers("text/html")
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()


def reader_loop(proc: subprocess.Popen, hub: Hub) -> None:
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(65536) if proc.stdout else b""
        if not chunk:
            break
        buf.extend(chunk)
        while True:
            start = buf.find(b"\xff\xd8")
            if start < 0:
                if len(buf) > 1:
                    del buf[:-1]
                break
            end = buf.find(b"\xff\xd9", start + 2)
            if end < 0:
                if start > 0:
                    del buf[:start]
                break
            frame = bytes(buf[start:end + 2])
            del buf[:end + 2]
            if len(frame) > 200:
                hub.publish(frame)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--display", default=os.environ.get("DISPLAY", ":99"))
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--scale", default="1024x640")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", default="5")
    ap.add_argument("--status-file", default="")
    args = ap.parse_args()

    status = Path(args.status_file) if args.status_file else None
    if status is not None:
        status.parent.mkdir(parents=True, exist_ok=True)
    hub = Hub(status)
    Handler.hub = hub

    ffmpeg = os.environ.get("FFMPEG_BIN", "ffmpeg")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats",
        "-f", "x11grab", "-draw_mouse", "0",
        "-framerate", str(args.fps), "-video_size", args.size,
        "-i", f"{args.display}.0" if not args.display.endswith(".") else args.display,
        "-vf", f"scale={args.scale}",
        "-c:v", "mjpeg", "-q:v", args.quality,
        "-f", "image2pipe", "-",
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("mjpeg_hub: ffmpeg not found", flush=True)
        return 1
    threading.Thread(target=reader_loop, args=(proc, hub), daemon=True).start()

    httpd = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    httpd.daemon_threads = True
    print(f"mjpeg_hub: serving http://0.0.0.0:{args.port}/stream.mjpg"
          f" ({args.scale} @ {args.fps} fps)", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            pass
        if status is not None:
            try:
                status.write_text("active=0\n", encoding="utf-8")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
