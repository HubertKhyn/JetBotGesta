import argparse
import socket
import unittest
from unittest.mock import patch

from common.protocol import Command, CommandName, decode_packet
from pc.sender import main, positive_number


class SenderTests(unittest.TestCase):
    def test_finite_count_includes_three_stops(self):
        with patch("pc.sender.CommandSender.send") as send, patch("pc.sender.socket.socket"), \
                patch("pc.sender.time.sleep"):
            main(["localhost", "--command", "FORWARD", "--speed", "2", "--count", "5"])
        self.assertEqual(send.call_count, 5)
        packets = [call[0][0] for call in send.call_args_list]
        self.assertEqual(packets[:-3], [Command(CommandName.FORWARD, 2)] * 2)
        self.assertEqual(packets[-3:], [Command(CommandName.STOP, None)] * 3)

    def test_forever_ignores_finite_no_auto_stop_on_interrupt(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.settimeout(1)
            port = sock.getsockname()[1]
            with patch("pc.sender.time.sleep", side_effect=KeyboardInterrupt):
                main(["127.0.0.1", "--port", str(port), "--command", "RIGHT", "--forever", "--no-auto-stop"])
            packets = [decode_packet(sock.recv(512)) for _ in range(4)]
        self.assertEqual([packet.command for packet in packets],
                         [Command(CommandName.RIGHT, 1)] + [Command(CommandName.STOP, None)] * 3)
        self.assertEqual([packet.sequence for packet in packets], [1, 2, 3, 4])

    def test_finite_no_auto_stop_does_not_send_stop(self):
        with patch("pc.sender.CommandSender.send") as send, patch("pc.sender.socket.socket"), \
                patch("pc.sender.time.sleep"):
            main(["localhost", "--command", "LEFT", "--count", "1", "--no-auto-stop"])
        send.assert_called_once_with(Command(CommandName.LEFT, 1))

    def test_non_finite_intervals_are_rejected(self):
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                positive_number(value)


if __name__ == "__main__":
    unittest.main()
