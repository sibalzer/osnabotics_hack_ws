#!/usr/bin/env python3
"""In-container MJPEG frame writer for the read-only Gazebo spectator.

Runs inside the gzlive2 spectator container (started by the host-side
test/dashboard/live_gazebo.sh, never by the evaluator): spawns ffmpeg
x11grab against the Xvfb screen that renders the spectator GUI, parses the
JPEG frames out of the image2pipe stream and atomically writes the latest one
to ``--out/latest.jpg`` plus a ``state.json`` (frames counter / fps /
container).

Read-only: it never talks to the simulator or its topics — it only captures
the pixels of the spectator GUI window.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

FFD8 = b"\xff\xd8"
FFD9 = b"\xff\xd9"


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_state(state_file: Path, frames: int, fps: float,
                display: str, size: str, scale: str) -> None:
    try:
        write_atomic(state_file, json.dumps({
            "frames": frames,
            "fps": round(fps, 2),
            "display": display,
            "video_size": size,
            "scale": scale,
            "container": os.uname().nodename,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=2).encode("utf-8"))
    except OSError:
        pass


def frame_loop(proc: subprocess.Popen, out_dir: Path, state_file: Path,
               display: str, size: str, scale: str) -> None:
    buf = bytearray()
    frames = 0
    fps = 0.0
    last_t = 0.0
    while True:
        try:
            chunk = proc.stdout.read(65536) if proc.stdout else b""
        except (OSError, ValueError):
            chunk = b""
        if not chunk:
            # ffmpeg died or buffer underrun: give it a beat, keep going
            time.sleep(0.1)
            continue
        buf.extend(chunk)
        while True:
            start = buf.find(FFD8)
            if start < 0:
                if len(buf) > 1:
                    del buf[:-1]
                break
            end = buf.find(FFD9, start + 2)
            if end < 0:
                if start > 0:
                    del buf[:start]
                break
            frame = bytes(buf[start:end + 2])
            del buf[:end + 2]
            if len(frame) > 200:
                write_atomic(out_dir / "latest.jpg", frame)
                frames += 1
                now = time.time()
                if last_t:
                    dt = max(1e-3, now - last_t)
                    fps = fps * 0.9 + (1.0 / dt) * 0.1 if fps else 1.0 / dt
                last_t = now
                write_state(state_file, frames, fps, display, size, scale)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="live/frames",
                    help="directory for latest.jpg + state.json")
    ap.add_argument("--state", default="", help="state.json path (default <out>/state.json)")
    ap.add_argument("--display", default=os.environ.get("DISPLAY", ":99"))
    ap.add_argument("--size", default="1280x800", help="X11 grab size")
    ap.add_argument("--scale", default="1024x640", help="output scale")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", default="5")
    args = ap.parse_args()

    out_dir = Path(args.out)
    state_file = Path(args.state) if args.state else out_dir / "state.json"
    out_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"frame_writer: capturing {args.display} {args.size} -> "
          f"{out_dir / 'latest.jpg'} ({args.scale})", flush=True)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("frame_writer: ffmpeg not found", flush=True)
        return 1
    try:
        frame_loop(proc, out_dir, state_file, args.display, args.size, args.scale)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
