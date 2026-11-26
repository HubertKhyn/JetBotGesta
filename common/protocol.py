"""Versioned UDP commands shared by the PC sender and JetBot receiver.

The Python standard library is sufficient, including on Python 3.6.
The protocol is for a trusted local network: packets are not authenticated.
"""

import json
import re
import uuid
from enum import Enum
from typing import NamedTuple, Optional

PROTOCOL = "jetbot-gesta"
VERSION = 1
MAX_PACKET_SIZE = 512
DEFAULT_PORT = 5005
_SESSION_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_FIELDS = {"protocol", "version", "session", "sequence", "command", "speed"}


class ProtocolError(ValueError):
    """A received or locally created command is invalid."""


class CommandName(str, Enum):
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STOP = "STOP"


ALLOWED_SPEEDS = {
    CommandName.FORWARD: frozenset((1, 2)),
    CommandName.BACKWARD: frozenset((1,)),
    CommandName.LEFT: frozenset((1,)),
    CommandName.RIGHT: frozenset((1,)),
    CommandName.STOP: frozenset((None,)),
}


class Command(NamedTuple):
    name: CommandName
    speed: Optional[int]


class Envelope(NamedTuple):
    session: str
    sequence: int
    command: Command


def new_session_id():
    # type: () -> str
    return uuid.uuid4().hex


def validate_command(command):
    # type: (Command) -> None
    try:
        name = CommandName(command.name)
        speeds = ALLOWED_SPEEDS[name]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ProtocolError("Unknown command.") from None

    if type(command.speed) not in (int, type(None)) or command.speed not in speeds:
        raise ProtocolError("Invalid speed for command {0}.".format(name.value))


def _validate_session(session):
    if not isinstance(session, str) or not _SESSION_PATTERN.fullmatch(session):
        raise ProtocolError("Session must contain 16 to 64 URL-safe characters.")


def _validate_sequence(sequence):
    if type(sequence) is not int or not 1 <= sequence < 2 ** 63:
        raise ProtocolError("Sequence must be an integer in the interval [1, 2^63).")


def encode_command(session, sequence, command):
    # type: (str, int, Command) -> bytes
    _validate_session(session)
    _validate_sequence(sequence)
    validate_command(command)
    packet = {
        "protocol": PROTOCOL,
        "version": VERSION,
        "session": session,
        "sequence": sequence,
        "command": CommandName(command.name).value,
        "speed": command.speed,
    }
    payload = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(payload) > MAX_PACKET_SIZE:
        raise ProtocolError("Packet exceeds the protocol size limit.")
    return payload


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("Duplicate JSON field.")
        result[key] = value
    return result


def _parse_json(payload):
    try:
        return json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
    except ProtocolError:
        raise
    except (ValueError, TypeError):
        raise ProtocolError("Packet is not a valid JSON message.") from None


def decode_packet(payload, allow_text=False):
    # type: (bytes, bool) -> Envelope
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_PACKET_SIZE:
        raise ProtocolError("Packet must contain 1 to 512 bytes.")
    if allow_text:
        return _decode_legacy_text(payload)
    try:
        packet = _parse_json(payload.decode("ascii"))
    except UnicodeError:
        raise ProtocolError("Packet is not ASCII JSON.") from None

    if not isinstance(packet, dict) or set(packet) != _FIELDS:
        raise ProtocolError("Packet fields differ from protocol version 1.")
    if packet["protocol"] != PROTOCOL or type(packet["version"]) is not int or packet["version"] != VERSION:
        raise ProtocolError("Unsupported protocol or version.")
    sequence = packet["sequence"]
    session = packet["session"]
    _validate_session(session)
    _validate_sequence(sequence)
    if not isinstance(packet["command"], str):
        raise ProtocolError("Command name must be a string.")
    command = _parse_command_parts(packet["command"], packet["speed"])
    return Envelope(session, sequence, command)


def _parse_command_parts(name, speed):
    try:
        command_name = CommandName(name)
    except (ValueError, TypeError):
        raise ProtocolError("Unknown command.") from None

    command = Command(command_name, speed)
    validate_command(command)
    return command


def _decode_legacy_text(payload):
    try:
        parts = payload.decode("ascii").split()
    except UnicodeError:
        raise ProtocolError("Legacy command must be ASCII text.") from None

    if len(parts) == 1:
        # STOP may omit speed; FORWARD/BACKWARD/LEFT/RIGHT must not.
        parts.append(None)
    if len(parts) != 2:
        raise ProtocolError("Legacy syntax is COMMAND [SPEED].")
    speed = None
    if parts[1] is not None:
        try:
            speed = int(parts[1])
        except ValueError:
            raise ProtocolError("Legacy speed must be an integer.") from None

    command = _parse_command_parts(parts[0], speed)
    return Envelope("legacy", 1, command)
