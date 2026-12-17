#!/usr/bin/env python3
"""Read hand gestures from a webcam and send UDP commands to JetBot.

Uses a single persistent CommandSender session, immediate STOP bursts on
stop/shutdown transitions, and a ~100 ms heartbeat during active movement so
the JetBot receiver watchdog stays satisfied.
"""

import argparse
import logging
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.protocol import DEFAULT_PORT, Command, CommandName  # noqa: E402
from pc.env_check import ensure_pc_ml_environment  # noqa: E402
from pc.landmarks import normalize_landmarks  # noqa: E402
from pc.sender import CommandSender, positive_number  # noqa: E402

LOGGER = logging.getLogger("pc.run")

DEFAULT_HOST = "10.251.168.130"
DEFAULT_CAMERA_STREAM_PORT = 8080
DEFAULT_DISPLAY_SCALE = 1.5
WINDOW_NAME = "JetBot gesture control (UDP)"
DEFAULT_MODEL_PATH = _SCRIPT_DIR / "gesture_model.joblib"
LABELS = ("forward", "backward", "left", "right", "none")
STOP_COMMAND = Command(CommandName.STOP, None)
STOP_BURST_COUNT = 3
_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"
_MAX_STREAM_BUFFER_BYTES = 2 * 1024 * 1024

LABEL_TO_COMMAND = {
    "forward": Command(CommandName.FORWARD, 1),
    "backward": Command(CommandName.BACKWARD, 1),
    "left": Command(CommandName.LEFT, 1),
    "right": Command(CommandName.RIGHT, 1),
    "none": STOP_COMMAND,
    "stop": STOP_COMMAND,
}


def gesture_to_command(label):
    # type: (str) -> Command
    return LABEL_TO_COMMAND.get(label, STOP_COMMAND)


class GestureSmoother(object):
    """Majority-vote smoothing over a sliding window of recent predictions."""

    def __init__(self, window_size=7):
        if window_size < 1:
            raise ValueError("Window size must be at least 1.")
        self._history = deque(maxlen=window_size)

    def update(self, label):
        self._history.append(label)
        return Counter(self._history).most_common(1)[0][0]

    def reset(self):
        self._history.clear()


class GestureCommander(object):
    """Translate frame-rate gesture commands into UDP heartbeat traffic."""

    def __init__(
        self,
        sender,
        heartbeat_interval=0.1,
        stop_burst=STOP_BURST_COUNT,
        clock=time.monotonic,
        armed=True,
    ):
        if not math.isfinite(heartbeat_interval) or heartbeat_interval <= 0:
            raise ValueError("Heartbeat interval must be a finite positive number.")
        if stop_burst < 1:
            raise ValueError("Stop burst count must be at least 1.")
        self._sender = sender
        self._heartbeat_interval = heartbeat_interval
        self._stop_burst = stop_burst
        self._clock = clock
        self._armed = bool(armed)
        self._last_command = STOP_COMMAND
        self._last_sent_at = None

    @property
    def armed(self):
        return self._armed

    @property
    def last_command(self):
        return self._last_command

    def set_armed(self, armed, now=None):
        """Enable or disable motion output; disarming immediately sends STOP."""
        armed = bool(armed)
        if self._armed and not armed:
            self._armed = False
            self.send_stop(now=now)
        else:
            self._armed = armed
        return self._armed

    def toggle_armed(self, now=None):
        """Toggle ARMED/DISARMED state and return the new armed flag."""
        return self.set_armed(not self._armed, now=now)

    def update(self, command, now=None):
        """Send immediately on transitions and periodically during movement."""
        now = self._clock() if now is None else now
        effective_command = command if self._armed else STOP_COMMAND
        if effective_command.name == CommandName.STOP:
            if self._last_command.name != CommandName.STOP:
                self.send_stop(now=now)
                return True
            return False

        changed = effective_command != self._last_command
        due = self._last_sent_at is None or (now - self._last_sent_at) >= self._heartbeat_interval
        if changed or due:
            self._sender.send(effective_command)
            self._last_command = effective_command
            self._last_sent_at = now
            return True
        return False

    def send_stop(self, now=None):
        """Send a redundant STOP burst to reduce UDP loss risk."""
        now = self._clock() if now is None else now
        for _ in range(self._stop_burst):
            self._sender.send(STOP_COMMAND)
        self._last_command = STOP_COMMAND
        self._last_sent_at = now


def resolve_jetbot_camera_url(value, host):
    """Resolve --jetbot-camera ('auto' -> http://<host>:8080/stream.mjpg)."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.lower() == "auto":
        return "http://{0}:{1}/stream.mjpg".format(host, DEFAULT_CAMERA_STREAM_PORT)
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError("JetBot camera URL must be 'auto' or start with http:// or https://.")
    return cleaned


class MjpegStreamReader(object):
    """Background MJPEG reader keeping only the newest frame without blocking."""

    def __init__(self, url, decoder=None, timeout=3.0, reconnect_delay=1.0, clock=time.monotonic):
        self.url = url
        self._decoder = decoder
        self._timeout = timeout
        self._reconnect_delay = reconnect_delay
        self._clock = clock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_frame = None
        self._last_frame_at = None
        self._status = "connecting..."
        self._active_response = None
        self._thread = threading.Thread(target=self._run, name="jetbot-fpv-reader", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        response = self._active_response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_frame(self, max_age=2.0):
        with self._lock:
            frame = self._latest_frame
            last_at = self._last_frame_at
            status = self._status
        if frame is None or last_at is None:
            return None, status
        if (self._clock() - last_at) > max_age:
            return None, "signal stale..."
        return frame, status

    def _set_status(self, status):
        with self._lock:
            self._status = status

    def _store_jpeg(self, jpeg_bytes):
        if self._decoder is not None:
            decoded = self._decoder(jpeg_bytes)
            if decoded is None:
                return
            item = decoded
        else:
            item = jpeg_bytes
        with self._lock:
            self._latest_frame = item
            self._last_frame_at = self._clock()
            self._status = "live"

    def _run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self._stop_event.is_set():
            self._set_status("connecting...")
            buf = bytearray()
            try:
                with opener.open(self.url, timeout=self._timeout) as response:
                    self._active_response = response
                    while not self._stop_event.is_set():
                        chunk = response.read(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        if len(buf) > _MAX_STREAM_BUFFER_BYTES:
                            buf.clear()
                            continue
                        latest_jpeg = None
                        while True:
                            start = buf.find(_JPEG_SOI)
                            if start == -1:
                                if len(buf) > 2:
                                    del buf[:-2]
                                break
                            end = buf.find(_JPEG_EOI, start + 2)
                            if end == -1:
                                if start > 0:
                                    del buf[:start]
                                break
                            latest_jpeg = bytes(buf[start:end + 2])
                            del buf[:end + 2]
                        if latest_jpeg is not None:
                            self._store_jpeg(latest_jpeg)
            except (urllib.error.URLError, OSError, ValueError) as error:
                if not self._stop_event.is_set():
                    LOGGER.debug("JetBot camera stream error (%s): %s", self.url, error)
                    self._set_status("reconnecting...")
            finally:
                self._active_response = None
            if not self._stop_event.is_set():
                self._stop_event.wait(self._reconnect_delay)


def _compose_side_by_side(cv2, np, webcam_frame, fpv_frame, fpv_status):
    target_h = webcam_frame.shape[0]
    if fpv_frame is not None and fpv_frame.size > 0:
        src_h, src_w = fpv_frame.shape[:2]
        target_w = max(1, int(round(src_w * (float(target_h) / float(src_h)))))
        right_panel = cv2.resize(fpv_frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(right_panel, (0, 0), (target_w, 42), (0, 0, 0), -1)
        cv2.putText(right_panel, "JetBot FPV", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    else:
        target_w = max(320, int(round(target_h * 4.0 / 3.0)))
        right_panel = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        cv2.putText(
            right_panel,
            "JetBot FPV: {0}".format(fpv_status),
            (20, target_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 180, 180),
            2,
        )
    return np.hstack((webcam_frame, right_panel))


def compute_window_size(frame_width, frame_height, scale):
    """Return scaled initial window dimensions (width, height) in pixels."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Display scale must be a finite positive number.")
    return (
        max(1, int(round(frame_width * scale))),
        max(1, int(round(frame_height * scale))),
    )


def _validate_port(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535.")
    return port


def _validate_confidence(value):
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError("Confidence threshold must be between 0.0 and 1.0.")
    return threshold


def _validate_window(value):
    size = int(value)
    if size < 1:
        raise argparse.ArgumentTypeError("Window size must be at least 1.")
    return size


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Control JetBot from webcam hand gestures over UDP.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="JetBot IP or hostname (default: %(default)s)")
    parser.add_argument("--port", type=_validate_port, default=DEFAULT_PORT, help="JetBot UDP port (default: 5005)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to joblib gesture model")
    parser.add_argument("--interval", type=positive_number, default=0.1, metavar="SECONDS",
                        help="UDP heartbeat interval during movement (default: 0.1)")
    parser.add_argument("--confidence", type=_validate_confidence, default=0.8,
                        help="Minimum classifier probability (default: 0.8)")
    parser.add_argument("--window", type=_validate_window, default=7,
                        help="Majority-vote smoothing window length (default: 7)")
    parser.add_argument("--armed", action="store_true",
                        help="Start ARMED immediately (default in GUI mode is safe DISARMED; toggle with Space)")
    parser.add_argument("--jetbot-camera", default=None, metavar="URL|auto",
                        help="Show JetBot MJPEG FPV side-by-side ('auto' uses http://<host>:8080/stream.mjpg)")
    parser.add_argument("--display-scale", type=positive_number, default=DEFAULT_DISPLAY_SCALE, metavar="FACTOR",
                        help="Initial preview window scale factor (default: 1.5; resizable in WM, f=fullscreen)")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Start preview window in fullscreen mode (toggle anytime with f)")
    parser.add_argument("--draw-landmarks", action="store_true",
                        help="Overlay MediaPipe 21-point hand skeleton on preview (toggle anytime with l)")
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV preview window")
    return parser.parse_args(argv)


def run_webcam(arguments):
    ensure_pc_ml_environment()
    import cv2
    import joblib
    import mediapipe as mp
    import numpy as np

    fpv_url = resolve_jetbot_camera_url(arguments.jetbot_camera, arguments.host)
    model_path = arguments.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError("Gesture model not found: {0}".format(model_path))

    clf = joblib.load(model_path)
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    smoother = GestureSmoother(window_size=arguments.window)

    cap = cv2.VideoCapture(arguments.camera)
    if not cap.isOpened():
        hands.close()
        raise RuntimeError("Could not open camera index {0}.".format(arguments.camera))

    fpv_reader = None
    if fpv_url is not None and not arguments.no_display:
        def _decode_jpeg(jpeg_bytes):
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

        fpv_reader = MjpegStreamReader(fpv_url, decoder=_decode_jpeg)
        fpv_reader.start()
        LOGGER.info("JetBot FPV viewer enabled: %s", fpv_url)

    initial_armed = arguments.armed or arguments.no_display
    window_initialized = False
    is_fullscreen = bool(arguments.fullscreen)
    show_landmarks = bool(arguments.draw_landmarks)
    mp_drawing = mp.solutions.drawing_utils
    mp_hand_connections = mp.solutions.hands.HAND_CONNECTIONS
    with CommandSender(arguments.host, arguments.port) as sender:
        commander = GestureCommander(sender, heartbeat_interval=arguments.interval, armed=initial_armed)
        LOGGER.info(
            "Streaming UDP gestures to %s:%d (session %s, interval %.2fs, state=%s).",
            arguments.host, arguments.port, sender.session, arguments.interval,
            "ARMED" if commander.armed else "DISARMED (press Space in preview window to ARM)",
        )
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    LOGGER.warning("Camera frame read failed; stopping robot.")
                    commander.send_stop()
                    break

                frame = cv2.flip(frame, 1)
                frame_height, frame_width = frame.shape[:2]
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                confidence = 0.0
                predicted_label = "no-hand"
                if result.multi_hand_landmarks:
                    features = np.asarray(
                        normalize_landmarks(result.multi_hand_landmarks[0], frame_width, frame_height),
                        dtype=np.float32,
                    ).reshape(1, -1)
                    probs = clf.predict_proba(features)[0]
                    best_idx = int(probs.argmax())
                    confidence = float(probs[best_idx])
                    predicted_label = LABELS[best_idx]
                    raw_label = predicted_label if confidence > arguments.confidence else "stop"
                    if raw_label == "none":
                        raw_label = "stop"
                else:
                    raw_label = "stop"

                stable_label = smoother.update(raw_label)
                command = gesture_to_command(stable_label)
                commander.update(command)

                if not arguments.no_display:
                    if show_landmarks and result.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            result.multi_hand_landmarks[0],
                            mp_hand_connections,
                        )
                    if commander.armed:
                        status_text = "ARMED | CMD: {0} ({1})".format(command.name.value, stable_label)
                        status_color = (0, 255, 0)
                    else:
                        status_text = "DISARMED [Space=ARM] | {0}".format(stable_label)
                        status_color = (0, 0, 255)
                    raw_text = "raw={0} ({1:.2f}) | {2}:{3} | l=skel f=full q=quit".format(
                        predicted_label, confidence, arguments.host, arguments.port
                    )
                    cv2.rectangle(frame, (0, 0), (frame_width, 78), (0, 0, 0), -1)
                    cv2.putText(frame, status_text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                    cv2.putText(frame, raw_text, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1)
                    if fpv_reader is not None:
                        fpv_frame, fpv_status = fpv_reader.get_frame()
                        display_frame = _compose_side_by_side(cv2, np, frame, fpv_frame, fpv_status)
                    else:
                        display_frame = frame
                    if not window_initialized:
                        window_flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
                        cv2.namedWindow(WINDOW_NAME, window_flags)
                        disp_h, disp_w = display_frame.shape[:2]
                        win_w, win_h = compute_window_size(disp_w, disp_h, arguments.display_scale)
                        cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                        if is_fullscreen:
                            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        window_initialized = True
                    cv2.imshow(WINDOW_NAME, display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        is_armed = commander.toggle_armed()
                        smoother.reset()
                        LOGGER.info("Control state changed: %s.", "ARMED" if is_armed else "DISARMED (STOP sent)")
                    if key == ord("l"):
                        show_landmarks = not show_landmarks
                        LOGGER.info("Hand skeleton overlay: %s.", "ON" if show_landmarks else "OFF")
                    if key == ord("f"):
                        is_fullscreen = not is_fullscreen
                        cv2.setWindowProperty(
                            WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                        )
        except KeyboardInterrupt:
            LOGGER.info("Keyboard interrupt: stopping.")
        finally:
            commander.send_stop()
            if fpv_reader is not None:
                fpv_reader.stop()
            cap.release()
            hands.close()
            if not arguments.no_display:
                cv2.destroyAllWindows()
    return 0


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    arguments = parse_arguments(argv)
    return run_webcam(arguments)


if __name__ == "__main__":
    sys.exit(main())
