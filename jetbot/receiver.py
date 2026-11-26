#!/usr/bin/env python3
"""Receive UDP commands and simulate motor outputs without hardware access.

Run from the repository root: python3 jetbot/receiver.py
The program is intentionally dry-run only. It has no motor implementation.
"""

import argparse
import logging
import math
import socket
import sys
import time
from pathlib import Path

# Bootstrap imports only when running as a script. With Python 3.6 namespace
# directories (no jetbot/__init__.py), "from jetbot import Robot" stays usable
# for official hardware after removing the repository root from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.protocol import (  # noqa: E402
    DEFAULT_PORT,
    MAX_PACKET_SIZE,
    Command,
    CommandName,
    ProtocolError,
    decode_packet,
)
from jetbot.controller import DryRunDrive, motor_speeds  # noqa: E402

LOGGER = logging.getLogger("jetbot.receiver")


class CommandReceiver(object):
    """Apply current commands while a single sender maintains a heartbeat."""

    def __init__(self, drive, watchdog_seconds=0.5, clock=time.monotonic):
        if not math.isfinite(watchdog_seconds) or watchdog_seconds <= 0:
            raise ValueError("Watchdog must be a finite positive number.")
        self.drive = drive
        self.watchdog_seconds = watchdog_seconds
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
        speeds = motor_speeds(command)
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


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Dry-run receiver: simulate motors; never control hardware.")
    parser.add_argument("--host", default="0.0.0.0", help="Listen address; default: all interfaces")
    parser.add_argument("--port", type=validate_port, default=DEFAULT_PORT)
    parser.add_argument("--watchdog", type=validate_watchdog, default=0.5, metavar="SECONDS")
    parser.add_argument("--allow-legacy", action="store_true",
                        help="DEBUG ONLY: accept plain-text STOP; movement is still rejected")
    return parser.parse_args(argv)


def run(argv=None, sock=None, receiver=None, poll_seconds=0.05):
    arguments = parse_arguments(argv)
    receiver = receiver or CommandReceiver(DryRunDrive(), arguments.watchdog)
    sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Poll interval must be a finite positive number.")
    # A single empty receive must not postpone the watchdog beyond its deadline.
    poll_seconds = min(poll_seconds, arguments.watchdog / 2.0)
    if sock.getsockname()[1] == 0:
        sock.bind((arguments.host, arguments.port))
    sock.settimeout(poll_seconds)
    LOGGER.info("Ready: DRY-RUN ONLY, listening on udp://%s:%d, watchdog %.2fs.",
                sock.getsockname()[0], sock.getsockname()[1], arguments.watchdog)
    try:
        while True:
            try:
                payload, address = sock.recvfrom(MAX_PACKET_SIZE + 1)
                envelope = decode_packet(payload, allow_text=arguments.allow_legacy)
                receiver.receive(envelope, address)
            except socket.timeout:
                pass
            except ProtocolError as error:
                LOGGER.warning("Discarded invalid packet from %s: %s", address, error)
            receiver.check_timeout()
    except KeyboardInterrupt:
        LOGGER.info("Keyboard interrupt: stopping.")
    finally:
        receiver.stop()
        sock.close()
    return 0


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        level=logging.INFO)
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
