#!/usr/bin/env python3
"""Standalone MJPEG HTTP camera streamer for JetBot (Python 3.6+ compatible).

Runs as a separate process from jetbot/receiver.py so camera failures or JPEG
encoding load can never stall UDP command handling or the motor watchdog.

Run inside the JetBot container environment where NVIDIA jetbot is installed:
    python3 /workspace/JetBotGesta/jetbot/camera_stream.py
"""

import argparse
import logging
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

LOGGER = logging.getLogger("jetbot.camera_stream")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 240
DEFAULT_FPS = 15
DEFAULT_QUALITY = 65
BOUNDARY = b"frame"

_INDEX_HTML = (
    b"<!doctype html><html><head><meta charset='utf-8'>"
    b"<title>JetBot FPV Camera</title>"
    b"<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;"
    b"display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;}"
    b"img{max-width:95vw;max-height:85vh;border:2px solid #444;}</style></head>"
    b"<body><h3>JetBot FPV Camera</h3><img src='/stream.mjpg' alt='JetBot FPV'></body></html>"
)


class _TerminationSignal(BaseException):
    """Internal signal exception so finally always releases the camera."""


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Python 3.6 compatible threaded HTTP server (ThreadingHTTPServer is 3.7+)."""

    daemon_threads = True
    allow_reuse_address = True


def _load_jetbot_camera(width, height, fps):
    """Import and open NVIDIA jetbot.Camera without repo-folder shadowing."""
    repo_root = str(Path(__file__).resolve().parents[1])
    original_path = list(sys.path)
    try:
        sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(repo_root)]
        try:
            from jetbot import Camera
        except ImportError as error:
            raise RuntimeError(
                "Official 'jetbot.Camera' package is not available in this Python environment. "
                "Run camera_stream.py inside the JetBot container where NVIDIA jetbot is installed."
            ) from error
    finally:
        sys.path = original_path
    return Camera.instance(width=width, height=height, fps=fps)


def _make_jpeg_encoder(quality):
    import cv2

    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]

    def _encode(frame):
        ok, encoded = cv2.imencode(".jpg", frame, params)
        if not ok:
            return None
        return encoded.tobytes()

    return _encode


class FrameBroadcaster(object):
    """Encode camera frames once per tick and share them across HTTP clients."""

    def __init__(self, camera, encoder, fps=DEFAULT_FPS):
        self._camera = camera
        self._encoder = encoder
        self._interval = 1.0 / float(fps)
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._latest_jpeg = None
        self._sequence = 0
        self._thread = threading.Thread(target=self._run, name="camera-broadcaster", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self):
        while not self._stop_event.is_set():
            started = time.monotonic()
            frame = getattr(self._camera, "value", None)
            if frame is not None:
                try:
                    jpeg = self._encoder(frame)
                except Exception as error:
                    LOGGER.warning("Frame JPEG encoding failed: %s", error)
                    jpeg = None
                if jpeg:
                    with self._condition:
                        self._latest_jpeg = jpeg
                        self._sequence += 1
                        self._condition.notify_all()
            elapsed = time.monotonic() - started
            remaining = self._interval - elapsed
            if remaining > 0:
                self._stop_event.wait(remaining)

    def get_latest(self):
        with self._condition:
            return self._latest_jpeg

    def wait_next(self, last_sequence, timeout=2.0):
        with self._condition:
            if not self._stop_event.is_set() and self._sequence == last_sequence:
                self._condition.wait(timeout=timeout)
            if self._stop_event.is_set():
                return None, self._sequence
            if self._sequence == last_sequence:
                return None, last_sequence
            return self._latest_jpeg, self._sequence


def make_handler_class(broadcaster):
    class MjpegHandler(BaseHTTPRequestHandler):
        def log_message(self, format_str, *args):
            LOGGER.debug("%s - " + format_str, self.address_string(), *args)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send_bytes(200, "text/html; charset=utf-8", _INDEX_HTML)
            elif path == "/health":
                self._send_bytes(200, "text/plain; charset=utf-8", b"ok\n")
            elif path == "/snapshot.jpg":
                jpeg = broadcaster.get_latest()
                if jpeg is None:
                    self._send_bytes(503, "text/plain; charset=utf-8", b"Camera warming up\n")
                else:
                    self._send_bytes(200, "image/jpeg", jpeg)
            elif path == "/stream.mjpg":
                self._stream_mjpeg()
            else:
                self._send_bytes(404, "text/plain; charset=utf-8", b"Not found\n")

        def _send_bytes(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _stream_mjpeg(self):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary={0}".format(
                BOUNDARY.decode("ascii")
            ))
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpeg, seq = broadcaster.wait_next(seq, timeout=2.0)
                    if jpeg is None:
                        if broadcaster._stop_event.is_set():
                            break
                        continue
                    header = (
                        b"--" + BOUNDARY + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                LOGGER.debug("Stream client disconnected: %s", self.client_address)

    return MjpegHandler


def _validate_port(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535.")
    return port


def _validate_positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


def _validate_quality(value):
    quality = int(value)
    if not 1 <= quality <= 100:
        raise argparse.ArgumentTypeError("JPEG quality must be between 1 and 100.")
    return quality


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Standalone JetBot MJPEG camera HTTP streamer.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=_validate_port, default=DEFAULT_PORT, help="HTTP port (default: 8080)")
    parser.add_argument("--width", type=_validate_positive_int, default=DEFAULT_WIDTH, help="Frame width (default: 320)")
    parser.add_argument("--height", type=_validate_positive_int, default=DEFAULT_HEIGHT, help="Frame height (default: 240)")
    parser.add_argument("--fps", type=_validate_positive_int, default=DEFAULT_FPS, help="Stream FPS (default: 15)")
    parser.add_argument("--quality", type=_validate_quality, default=DEFAULT_QUALITY, help="JPEG quality 1-100 (default: 65)")
    return parser.parse_args(argv)


def run(argv=None, camera=None, encoder=None):
    arguments = parse_arguments(argv)
    owned_camera = camera is None
    if camera is None:
        camera = _load_jetbot_camera(arguments.width, arguments.height, arguments.fps)
    if encoder is None:
        encoder = _make_jpeg_encoder(arguments.quality)

    broadcaster = FrameBroadcaster(camera, encoder, fps=arguments.fps)
    broadcaster.start()
    server = ThreadedHTTPServer((arguments.host, arguments.port), make_handler_class(broadcaster))

    previous_sigterm = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum, frame):
            raise _TerminationSignal()
        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    bound_host, bound_port = server.server_address
    LOGGER.info(
        "JetBot camera stream ready at http://%s:%d/stream.mjpg (%dx%d @ %d fps, q=%d).",
        bound_host, bound_port, arguments.width, arguments.height, arguments.fps, arguments.quality,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        LOGGER.info("Keyboard interrupt: stopping camera stream.")
    except _TerminationSignal:
        LOGGER.info("Termination signal received: stopping camera stream.")
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm)
        broadcaster.stop()
        server.server_close()
        if owned_camera and hasattr(camera, "stop"):
            camera.stop()
    return 0


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
