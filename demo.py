#!/usr/bin/env python3
"""Single-target NanoTrack demo for the IMX219 camera on mozi."""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
from threading import Lock, Thread
from time import perf_counter, sleep
from urllib.parse import urlsplit

import cv2

from tracking import PersonVerifier, TargetState, visible_box


HERE = Path(__file__).resolve().parent


def start_tracker(frame, box):
    params = cv2.TrackerNano_Params()
    params.backbone = str(HERE / "models/nanotrack_backbone_sim.onnx")
    params.neckhead = str(HERE / "models/nanotrack_head_sim.onnx")
    params.backend = cv2.dnn.DNN_BACKEND_OPENCV
    params.target = cv2.dnn.DNN_TARGET_CPU
    tracker = cv2.TrackerNano_create(params)
    tracker.init(frame, box)
    return tracker


def validate_roi(values, image):
    if not isinstance(values, list) or len(values) != 4 or any(type(n) is not int for n in values):
        raise ValueError("ROI must contain four pixel coordinates")
    x, y, w, h = values
    height, width = image.shape[:2]
    if x < 0 or y < 0 or w < 8 or h < 8 or x + w > width or y + h > height:
        raise ValueError("Select a box at least 8 x 8 pixels inside the image")
    return x, y, w, h


class Preview:
    def __init__(self):
        self.lock = Lock()
        self.current = None
        self.snapshots = deque(maxlen=32)
        self.pinned = None
        self.command = None

    def publish(self, frame, stats):
        with self.lock:
            self.current = (frame, stats)

    def latest(self):
        with self.lock:
            if self.current is not None:
                self.snapshots.append(self.current)
            return self.current

    def pin(self, number):
        with self.lock:
            for frame, stats in reversed(self.snapshots):
                if stats["frame"] == number:
                    self.pinned = (number, frame)
                    return
        raise ValueError("Frame expired. Select the target again.")

    def select(self, number, values):
        with self.lock:
            if self.pinned is None or self.pinned[0] != number:
                raise ValueError("Select the target again.")
            frame = self.pinned[1]
            box = validate_roi(values, frame)
            self.command = ("select", frame, box)
            self.pinned = None

    def reset(self):
        with self.lock:
            self.command = ("reset", None, None)
            self.pinned = None

    def take_command(self):
        with self.lock:
            command, self.command = self.command, None
            return command


def make_handler(state):
    page = (HERE / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def respond(self, code, content_type, payload, metadata=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if metadata is not None:
                self.send_header("X-Tracking", json.dumps(metadata))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.respond(200, "text/html; charset=utf-8", page)
            elif path == "/frame.jpg":
                latest = state.latest()
                if latest is None:
                    self.respond(503, "text/plain", b"Waiting for camera")
                    return
                frame, metadata = latest
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    self.respond(200, "image/jpeg", jpg.tobytes(), metadata)
                else:
                    self.respond(500, "text/plain", b"Could not encode camera frame")
            else:
                self.respond(404, "text/plain", b"Not found")

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/pin", "/track", "/reset"):
                self.respond(404, "text/plain", b"Not found")
                return
            origin = self.headers.get("Origin")
            # VS Code may forward the board port 8765 to local port 8766.
            allowed = {
                f"http://{host}:{port}"
                for host in ("localhost", "127.0.0.1")
                for port in (self.server.server_port, 8766)
            }
            if origin and origin not in allowed:
                self.respond(403, "text/plain", b"Invalid origin")
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, "text/plain", b"Expected JSON")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 512:
                    raise ValueError("Invalid request length")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                if path == "/pin":
                    state.pin(payload.get("frame"))
                elif path == "/track":
                    state.select(payload.get("frame"), payload.get("box"))
                else:
                    state.reset()
            except (ValueError, UnicodeError) as exc:
                self.respond(400, "text/plain; charset=utf-8", str(exc).encode())
                return
            self.respond(200, "application/json", b"{}")

    return Handler


def open_input(cap, args):
    if args.video:
        if not cap.open(str(args.video)):
            raise RuntimeError(f"Could not open video: {args.video}")
        return
    from nanotrack_demo.camera import list_cameras, open_camera

    cameras = list_cameras()
    if args.camera not in cameras:
        raise RuntimeError(f"Available camera IDs: {list(cameras)}")
    direct = args.source_size == "512x384"
    size = (512, 384) if direct else (640, 480)
    open_camera(cap, cameras[args.camera], size, crop=direct, low_latency=True, source=args.source_size)


def run(args):
    if not hasattr(cv2, "TrackerNano_create") or not hasattr(cv2, "TrackerNano_Params"):
        raise RuntimeError(f"OpenCV {cv2.__version__} does not expose TrackerNano")
    cv2.setNumThreads(args.threads)
    sys.path.insert(0, str(HERE.parent))
    cap = cv2.VideoCapture()
    server = None
    state = Preview()
    tracker = None
    target_state = TargetState(args.min_score)
    verifier = None
    clock = deque(maxlen=21)
    frame_id = 0
    try:
        if not args.tracker_only:
            verifier = PersonVerifier(HERE.parent / "models")
        open_input(cap, args)
        while args.frames == 0 or frame_id < args.frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                if args.video and frame_id:
                    break
                raise RuntimeError("No frame received")
            frame_id += 1
            if not args.headless and server is None:
                server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
                server.daemon_threads = True
                Thread(target=server.serve_forever, daemon=True).start()
                print(f"NanoTrack preview ready on http://127.0.0.1:{args.port}", file=sys.stderr, flush=True)
            command = state.take_command()
            if frame_id == 1 and args.roi:
                command = ("select", frame, validate_roi(args.roi, frame))
            box, score, track_ms = None, None, None
            if command:
                target_state.reset("ready")
                if verifier is not None:
                    verifier.reset()
                if command[0] == "reset":
                    tracker = None
                else:
                    _, template, initial_box = command
                    tracker = start_tracker(template, initial_box)
                    target_state.set_template(template, initial_box)
            if tracker is not None:
                start = perf_counter()
                found, tracked = tracker.update(frame)
                track_ms = round((perf_counter() - start) * 1000, 1)
                raw_score = tracker.getTrackingScore()
                score = raw_score if math.isfinite(raw_score) else None
                candidate = visible_box(tracked, frame.shape) if found else None
                candidate = target_state.check_appearance(frame, candidate)
                confirmed = verifier.update(frame, candidate) if verifier is not None else None
                box = target_state.update(candidate, score, confirmed)
                if target_state.status == "lost":
                    tracker = None
            now = perf_counter()
            clock.append(now)
            fps = round((len(clock) - 1) / (now - clock[0]), 2) if len(clock) > 1 else None
            stats = {
                "frame": frame_id, "size": [frame.shape[1], frame.shape[0]],
                "box": box, "status": target_state.status,
                "score": round(score, 3) if score is not None else None,
                "track_ms": track_ms, "fps": fps,
            }
            state.publish(frame, stats)
            if args.headless:
                print(json.dumps(stats), flush=True)
            if args.video and not args.headless:
                sleep(0.04)
    finally:
        cap.release()
        if verifier is not None:
            verifier.close()
        if server is not None:
            server.shutdown()
            server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--source-size", choices=("512x384", "1600x1200", "3200x2400"), default="1600x1200")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=0.70)
    parser.add_argument("--tracker-only", action="store_true", help="Disable the YOLO person check for other targets.")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames. 0 runs continuously.")
    parser.add_argument("--headless", action="store_true", help="Output JSON lines instead of a web preview.")
    args = parser.parse_args()
    if args.threads < 1 or args.frames < 0 or not 1 <= args.port <= 65535 or not 0.0 <= args.min_score <= 1.0:
        parser.error("Invalid threads, frame limit, port or score")
    if args.headless and args.roi is None:
        parser.error("--headless requires --roi X Y W H")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"NanoTrack: {exc}\n")


if __name__ == "__main__":
    main()

