import json
import unittest

from common.protocol import (
    Command,
    CommandName,
    Envelope,
    ProtocolError,
    decode_packet,
    encode_command,
    new_session_id,
)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.session = new_session_id()

    def packet(self, **overrides):
        packet = json.loads(encode_command(self.session, 5, Command(CommandName.FORWARD, 1)))
        packet.update(overrides)
        return json.dumps(packet).encode("ascii")

    def test_all_approved_commands_round_trip(self):
        for name, speed in [
            (CommandName.FORWARD, 1),
            (CommandName.FORWARD, 2),
            (CommandName.BACKWARD, 1),
            (CommandName.LEFT, 1),
            (CommandName.RIGHT, 1),
            (CommandName.STOP, None),
        ]:
            expected = Envelope(self.session, 3, Command(name, speed))
            self.assertEqual(decode_packet(encode_command(self.session, 3, expected.command)), expected)

    def test_two_forward_speeds_only(self):
        for speed in (0, 3, -1, 1.5, 2.0, True, "1"):
            with self.subTest(speed=speed), self.assertRaises(ProtocolError):
                encode_command(self.session, 1, Command(CommandName.FORWARD, speed))

    def test_other_movement_rejects_missing_or_second_speed(self):
        for name in (CommandName.BACKWARD, CommandName.LEFT, CommandName.RIGHT):
            for speed in (None, 2):
                with self.subTest(name=name, speed=speed), self.assertRaises(ProtocolError):
                    encode_command(self.session, 1, Command(name, speed))

    def test_off_protocol_fields_version_and_types_are_rejected(self):
        invalid_packets = [
            self.packet(version=True),
            self.packet(version=2),
            self.packet(sequence=True),
            self.packet(sequence=0),
            self.packet(sequence=-3),
            self.packet(session="short"),
            self.packet(protocol="other"),
            self.packet(command=1),
            self.packet(speed=1, extra="discard me"),
        ]
        for payload in invalid_packets:
            with self.subTest(payload=payload), self.assertRaises(ProtocolError):
                decode_packet(payload)

    def test_malformed_oversize_unicode_and_duplicate_fields_rejected(self):
        payloads = [
            b"{}", b"not-json", b"\xff", b"", b" " * 513,
            b'{"protocol":1,"protocol":"jetbot-gesta","version":1,"session":"'
            + self.session.encode("ascii") + b'","sequence":1,"command":"STOP","speed":null}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ProtocolError):
                decode_packet(payload)

    def test_json_is_default_not_unsafe_plain_text(self):
        with self.assertRaises(ProtocolError):
            decode_packet(b"FORWARD 2")
        with self.assertRaises(ProtocolError):
            decode_packet(b"STOP")


if __name__ == "__main__":
    unittest.main()
