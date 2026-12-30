"""Thread-safe latest frame cache and classic preview."""
from http.server import BaseHTTPRequestHandler
from threading import Lock
from urllib.parse import urlsplit
import json
import cv2
from pathlib import Path

WEB = Path(__file__).resolve().parent / 'web'

class Preview:
    def __init__(self):
        self.lock = Lock()
        self.frames = {}
        self.encode_lock = Lock()
        self.encoded = {}

    def put(self, key, frame, data):
        with self.lock:
            self.frames[key] = (frame, data)

    def get(self, key):
        with self.lock:
            return self.frames.get(key)

    def jpeg(self, key):
        # The camera and tracker do not wait for JPEG encoding or the browser.
        with self.encode_lock:
            latest = self.get(key)
            if latest is None:
                return None
            frame, meta = latest
            cached = self.encoded.get(key)
            if cached is not None and cached[0] == frame.number:
                return cached[1], meta
            image = frame.image
            height, width = image.shape[:2]
            if max(width, height) > 640:
                scale = 640 / max(width, height)
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 74])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            payload = jpeg.tobytes()
            self.encoded[key] = (frame.number, payload)
            return payload, meta

    def handler(self):
        state = self
        page = (WEB / "fusion.html").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):
                pass

            def send(self, status, kind, payload, meta=None):
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    if meta is not None:
                        self.send_header("X-Tracking", json.dumps(meta))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                route = urlsplit(self.path).path
                if route == "/":
                    self.send(200, "text/html; charset=utf-8", page)
                    return
                key = {"/live.jpg": "live", "/yolo.jpg": "yolo"}.get(route)
                if key is None:
                    self.send(404, "text/plain", b"Not found")
                    return
                try:
                    latest = state.jpeg(key)
                except (RuntimeError, cv2.error):
                    self.send(500, "text/plain", b"JPEG encode failed")
                    return
                if latest is None:
                    self.send(503, "text/plain", b"Waiting for a frame")
                    return
                payload, meta = latest
                self.send(200, "image/jpeg", payload, meta)

        return Handler
