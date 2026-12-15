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
import time
from collections import Counter, deque
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.protocol import DEFAULT_PORT, Command, CommandName  # noqa: E402
from pc.landmarks import normalize_landmarks  # noqa: E402
from pc.sender import CommandSender, positive_number  # noqa: E402

LOGGER = logging.getLogger("pc.run")

DEFAULT_HOST = "10.251.168.130"
DEFAULT_MODEL_PATH = _SCRIPT_DIR / "gesture_model.joblib"
LABELS = ("forward", "backward", "left", "right", "none")
STOP_COMMAND = Command(CommandName.STOP, None)
STOP_BURST_COUNT = 3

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
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV preview window")
    return parser.parse_args(argv)


def run_webcam(arguments):
    import cv2
    import joblib
    import mediapipe as mp
    import numpy as np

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

    initial_armed = arguments.armed or arguments.no_display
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
                    if commander.armed:
                        status_text = "ARMED | CMD: {0} | stable={1}".format(command.name.value, stable_label)
                        status_color = (0, 255, 0)
                    else:
                        status_text = "DISARMED (Space=ARM) | preview={0}".format(stable_label)
                        status_color = (0, 0, 255)
                    raw_text = "raw={0} ({1:.2f}) | UDP {2}:{3} (Space=ARM/DISARM, q=quit)".format(
                        predicted_label, confidence, arguments.host, arguments.port
                    )
                    cv2.putText(frame, status_text, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2)
                    cv2.putText(frame, raw_text, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
                    cv2.imshow("JetBot gesture control (UDP)", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        is_armed = commander.toggle_armed()
                        smoother.reset()
                        LOGGER.info("Control state changed: %s.", "ARMED" if is_armed else "DISARMED (STOP sent)")
        except KeyboardInterrupt:
            LOGGER.info("Keyboard interrupt: stopping.")
        finally:
            commander.send_stop()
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
