"""Send test commands over UDP; no camera or robot dependency is required.

Example: python3 pc/sender.py 192.168.1.20 --command FORWARD --speed 2
Press Ctrl+C during --forever to send STOP three times. For a finite test,
--count includes the final STOP packets unless --no-auto-stop is requested.
The AI program should reuse one CommandSender for its entire session.
"""

import argparse
import math
import socket
import sys
import time
from pathlib import Path

# Add only the repository root; do not import a project package named "jetbot".
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.protocol import (  # noqa: E402
    DEFAULT_PORT,
    Command,
    CommandName,
    encode_command,
    new_session_id,
)


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Must be greater than zero.")
    return number


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


class CommandSender(object):
    """A persistent session with monotonically increasing packet sequences."""

    def __init__(self, host, port=DEFAULT_PORT, session=None, sock=None):
        self.host = host
        self.port = port
        self.session = session or new_session_id()
        self.sequence = 1
        self.socket = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, command):
        payload = encode_command(self.session, self.sequence, command)
        self.socket.sendto(payload, (self.host, self.port))
        self.sequence += 1

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Send JetBot test commands over UDP (dry-run friendly).")
    parser.add_argument("host", help="JetBot hostname or IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--command", required=True, type=CommandName,
                        choices=list(CommandName), metavar="COMMAND",
                        help="FORWARD, BACKWARD, LEFT, RIGHT or STOP")
    parser.add_argument("--speed", type=int, default=1, help="FORWARD: 1 or 2; other movement: 1")
    parser.add_argument("--interval", type=positive_number, default=0.1, metavar="SECONDS")
    parser.add_argument("--no-auto-stop", action="store_true",
                        help="Do not append three STOP messages after a finite non-STOP test")
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--count", type=positive_integer, default=None,
                       help="Total packets including the three automatic STOP messages")
    count.add_argument("--forever", action="store_true", help="Repeat until Ctrl+C, then send STOP three times")
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(argv)
    if not 1 <= arguments.port <= 65535:
        raise SystemExit("Port must be between 1 and 65535.")
    speed = None if arguments.command == CommandName.STOP else arguments.speed
    command = Command(arguments.command, speed)
    count = arguments.count if arguments.count is not None else 10
    if not arguments.forever and count <= 3 and command.name != CommandName.STOP and not arguments.no_auto_stop:
        raise SystemExit("Non-STOP test needs at least four packets, or use --no-auto-stop.")
    if command.name == CommandName.STOP:
        stop_count = 0
    else:
        stop_count = 0 if arguments.no_auto_stop and not arguments.forever else 3
    movement_count = None if arguments.forever else count - stop_count
    with CommandSender(arguments.host, arguments.port) as sender:
        print("Sending {0} speed={1} to {2}:{3} over UDP (session {4}).".format(
            command.name.value, command.speed, arguments.host, arguments.port, sender.session
        ))
        try:
            sent = 1
            while arguments.forever or sent <= movement_count:
                sender.send(command)
                if not arguments.forever and sent >= movement_count:
                    break
                time.sleep(arguments.interval)
                if arguments.forever and sent % 20 == 0:
                    print("Sent {0} packets; Ctrl+C will stop the command.".format(sent))
                sent += 1
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            for _ in range(stop_count):
                sender.send(command if command.name == CommandName.STOP else Command(CommandName.STOP, None))


if __name__ == "__main__":
    main()
