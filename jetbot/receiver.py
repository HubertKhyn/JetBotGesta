#!/usr/bin/env python3
"""Receive UDP commands and control JetBot motors (dry-run by default).

Run from the repository root: python3 jetbot/receiver.py
Pass --hardware only inside the JetBot environment when ready to drive motors.
"""

import argparse
import logging
import math
import signal
import socket
import sys
import threading
import time
from pathlib import Path

# Bootstrap imports only when running as a script. Importing sibling controller
# directly when __package__ is empty avoids triggering a "jetbot" package lookup
# that would collide with NVIDIA's installed "jetbot" package in --hardware mode.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.protocol import (  # noqa: E402
    DEFAULT_PORT,
    MAX_PACKET_SIZE,
    Command,
    CommandName,
    ProtocolError,
    decode_packet,
)

if __package__:
    from .controller import TURN_SPEED, DryRunDrive, JetBotDrive, motor_speeds  # noqa: E402
else:
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    from controller import TURN_SPEED, DryRunDrive, JetBotDrive, motor_speeds  # noqa: E402

LOGGER = logging.getLogger("jetbot.receiver")


class _TerminationSignal(BaseException):
    """Internal signal exception so finally always stops the motors."""


class CommandReceiver(object):
    """Apply current commands while a single sender maintains a heartbeat."""

    def __init__(self, drive, watchdog_seconds=0.5, clock=time.monotonic, turn_speed=TURN_SPEED):
        if not math.isfinite(watchdog_seconds) or watchdog_seconds <= 0:
            raise ValueError("Watchdog must be a finite positive number.")
        if not math.isfinite(turn_speed) or not 0.0 < turn_speed <= 1.0:
            raise ValueError("Turn speed must be a finite number in (0, 1].")
        self.drive = drive
        self.watchdog_seconds = watchdog_seconds
        self.turn_speed = turn_speed
        self.clock = clock
        self.active_session = None
        self.sender_address = None
        self.last_sequence = 0
        self.last_contact = None
        self.current = Command(CommandName.STOP, None)
        self.timed_out = True
        self.drive.stop()

    def receive(self, envelope, address, now=None):
        """Return True only if the packet refreshes motion or locks a sender."""
        now = self.clock() if now is None else now
        if envelope.session == "legacy":
            if envelope.command.name == CommandName.STOP:
                self._stop("legacy STOP", now)
            else:
                LOGGER.error("Refusing movement from unversioned legacy command at %s.", address)
            return False

        if envelope.command.name == CommandName.STOP:
            self._handle_stop(envelope, address, now)
            return False

        if self.timed_out:
            # The first sender after start/STOP/timeout acquires control. Reset
            # the contact even if the sender skipped initial sequence numbers.
            self._start_session(envelope.session, address, now)
        elif envelope.session != self.active_session:
            LOGGER.warning("Ignored different sender session at %s while %s is active.",
                           address, self.sender_address)
            return False
        # One session maps to one address, mitigating accidental cross-talk on
        # the trusted network. Rebinding is possible again after STOP/timeout.
        elif address != self.sender_address:
            LOGGER.warning("Ignored changed address %s; active sender is %s.",
                           address, self.sender_address)
            return False
        elif envelope.sequence <= self.last_sequence:
            LOGGER.warning("Ignored stale movement sequence %d (latest %d).",
                           envelope.sequence, self.last_sequence)
            return False

        self.last_sequence = envelope.sequence
        self.last_contact = now
        self._apply(envelope.command, "received valid command", now)
        return True

    def _start_session(self, session, address, now):
        LOGGER.info("Sender session acquired: %s at %s.", session, address)
        self.active_session = session
        self.sender_address = address
        self.last_sequence = 0
        self.last_contact = now
        self.timed_out = False

    def _handle_stop(self, envelope, address, now):
        if not self.timed_out and envelope.session == self.active_session and envelope.sequence <= self.last_sequence:
            LOGGER.warning("Stale STOP received; already stopped or ignored in favor of newer command.")
        elif not self.timed_out and envelope.session != self.active_session:
            # A different sender cannot acquire movement merely by sending STOP.
            LOGGER.warning("STOP from %s released active sender %s.", address, self.sender_address)
        self._stop("explicit STOP from {0}".format(address), now)

    def _stop(self, reason, now):
        self.active_session = None
        self.sender_address = None
        self.last_sequence = 0
        self.last_contact = None
        self.timed_out = True
        self._apply(Command(CommandName.STOP, None), reason, now)

    def _apply(self, command, reason, now):
        if not self.timed_out and command.name != CommandName.STOP:
            self.last_contact = now
        self.current = command
        speeds = motor_speeds(command, turn_speed=self.turn_speed)
        self.drive.set_motors(speeds)
        LOGGER.info("State %s speed=%s -> left=%.2f right=%.2f (%s)",
                    command.name.value, command.speed,
                    speeds.left, speeds.right, reason)

    def check_timeout(self, now=None):
        now = self.clock() if now is None else now
        if (not self.timed_out and self.last_contact is not None
                and now - self.last_contact >= self.watchdog_seconds):
            self._stop("watchdog timeout after %.3f s" % self.watchdog_seconds, now)
            return True
        return False

    def stop(self):
        # Use the drive's explicit stop hook independently of any session.
        # Unlike ordinary state transitions, shutdown may request STOP again.
        self.active_session = None
        self.sender_address = None
        self.last_sequence = 0
        self.last_contact = None
        self.timed_out = True
        self.current = Command(CommandName.STOP, None)
        self.drive.stop()
        LOGGER.info("Drive STOP requested directly (receiver shutdown).")


def validate_watchdog(value):
    result = float(value)
    if not math.isfinite(result) or not 0.05 <= result <= 10:
        raise argparse.ArgumentTypeError("Watchdog must be between 0.05 and 10 seconds.")
    return result


def validate_port(value):
    result = int(value)
    if not 1 <= result <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535.")
    return result


def validate_turn_speed(value):
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result <= 1.0:
        raise argparse.ArgumentTypeError("Turn speed must be a finite number in (0, 1].")
    return result


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="UDP command receiver with watchdog fail-safe (dry-run by default)."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Listen address; default: all interfaces")
    parser.add_argument("--port", type=validate_port, default=DEFAULT_PORT)
    parser.add_argument("--watchdog", type=validate_watchdog, default=0.5, metavar="SECONDS")
    parser.add_argument("--turn-speed", type=validate_turn_speed, default=TURN_SPEED, metavar="SPEED",
                        help="In-place rotation speed in (0, 1]; default: %(default).2f")
    parser.add_argument("--hardware", action="store_true",
                        help="Control real NVIDIA jetbot.Robot motors instead of dry-run simulation")
    parser.add_argument("--allow-legacy", action="store_true",
                        help="DEBUG ONLY: accept plain-text STOP; movement is still rejected")
    return parser.parse_args(argv)


def _is_socket_bound(sock):
    try:
        return sock.getsockname()[1] != 0
    except OSError:
        # Windows (Winsock) raises WinError 10022 (WSAEINVAL) on unbound sockets.
        return False


def run(argv=None, sock=None, receiver=None, poll_seconds=0.05):
    arguments = parse_arguments(argv)
    if receiver is None:
        drive = JetBotDrive() if arguments.hardware else DryRunDrive()
        receiver = CommandReceiver(drive, arguments.watchdog, turn_speed=arguments.turn_speed)
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Poll interval must be a finite positive number.")
    created_sock = sock is None
    if created_sock:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # A single empty receive must not postpone the watchdog beyond its deadline.
    poll_seconds = min(poll_seconds, arguments.watchdog / 2.0)

    previous_sigterm = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum, frame):
            raise _TerminationSignal()
        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    try:
        if created_sock or not _is_socket_bound(sock):
            sock.bind((arguments.host, arguments.port))
        sock.settimeout(poll_seconds)
        bound_host, bound_port = sock.getsockname()
        mode = "HARDWARE MOTORS ENABLED" if arguments.hardware else "DRY-RUN ONLY"
        LOGGER.info("Ready: %s, listening on udp://%s:%d, watchdog %.2fs.",
                    mode, bound_host, bound_port, arguments.watchdog)
        while True:
            try:
                payload, address = sock.recvfrom(MAX_PACKET_SIZE + 1)
                envelope = decode_packet(payload, allow_text=arguments.allow_legacy)
                receiver.receive(envelope, address)
            except socket.timeout:
                pass
            except ConnectionResetError:
                # Windows Winsock can raise WinError 10054 on unconnected UDP sockets
                # after ICMP Port Unreachable; ignore and keep listening.
                pass
            except ProtocolError as error:
                LOGGER.warning("Discarded invalid packet from %s: %s", address, error)
            receiver.check_timeout()
    except KeyboardInterrupt:
        LOGGER.info("Keyboard interrupt: stopping.")
    except _TerminationSignal:
        LOGGER.info("Termination signal received: stopping.")
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm)
        receiver.stop()
        sock.close()
    return 0


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        level=logging.INFO)
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
