import socket
import unittest

from common.protocol import Command, CommandName, decode_packet
from jetbot.controller import STOP, TURN_SPEED, MotorSpeeds
from jetbot.receiver import CommandReceiver
from pc.run import GestureCommander, GestureSmoother, gesture_to_command, parse_arguments
from pc.sender import CommandSender


class FakeClock(object):
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RecordingSender(object):
    def __init__(self):
        self.sent = []

    def send(self, command):
        self.sent.append(command)


class RecordingDrive(object):
    def __init__(self):
        self.outputs = []

    def set_motors(self, speeds):
        self.outputs.append(speeds)

    def stop(self):
        self.set_motors(STOP)


class GestureRunTests(unittest.TestCase):
    def test_label_to_command_mapping(self):
        self.assertEqual(gesture_to_command("forward"), Command(CommandName.FORWARD, 1))
        self.assertEqual(gesture_to_command("backward"), Command(CommandName.BACKWARD, 1))
        self.assertEqual(gesture_to_command("left"), Command(CommandName.LEFT, 1))
        self.assertEqual(gesture_to_command("right"), Command(CommandName.RIGHT, 1))
        self.assertEqual(gesture_to_command("none"), Command(CommandName.STOP, None))
        self.assertEqual(gesture_to_command("stop"), Command(CommandName.STOP, None))
        self.assertEqual(gesture_to_command("unknown"), Command(CommandName.STOP, None))

    def test_smoother_uses_majority_vote(self):
        smoother = GestureSmoother(window_size=3)
        self.assertEqual(smoother.update("stop"), "stop")
        self.assertEqual(smoother.update("left"), "stop")
        self.assertEqual(smoother.update("left"), "left")
        self.assertEqual(smoother.update("right"), "left")
        self.assertEqual(smoother.update("right"), "right")

    def test_commander_sends_immediately_on_change_and_heartbeats_during_motion(self):
        clock = FakeClock()
        sender = RecordingSender()
        commander = GestureCommander(sender, heartbeat_interval=0.1, stop_burst=3, clock=clock)

        # Idle STOP does not spam packets before any movement.
        self.assertFalse(commander.update(Command(CommandName.STOP, None)))
        self.assertEqual(sender.sent, [])

        # Movement starts immediately.
        self.assertTrue(commander.update(Command(CommandName.LEFT, 1)))
        self.assertEqual(sender.sent, [Command(CommandName.LEFT, 1)])

        # Within heartbeat interval, same command is not resent.
        clock.advance(0.05)
        self.assertFalse(commander.update(Command(CommandName.LEFT, 1)))
        self.assertEqual(len(sender.sent), 1)

        # At heartbeat interval, continuous rotation is refreshed.
        clock.advance(0.05)
        self.assertTrue(commander.update(Command(CommandName.LEFT, 1)))
        self.assertEqual(len(sender.sent), 2)

        # Direction switch sends immediately without waiting for heartbeat.
        clock.advance(0.02)
        self.assertTrue(commander.update(Command(CommandName.RIGHT, 1)))
        self.assertEqual(sender.sent[-1], Command(CommandName.RIGHT, 1))

        # Returning to STOP sends a 3-packet burst, then stays quiet.
        clock.advance(0.01)
        self.assertTrue(commander.update(Command(CommandName.STOP, None)))
        self.assertEqual(sender.sent[-3:], [Command(CommandName.STOP, None)] * 3)
        clock.advance(0.5)
        self.assertFalse(commander.update(Command(CommandName.STOP, None)))
        self.assertEqual(len(sender.sent), 6)

    def test_end_to_end_udp_loopback_with_receiver(self):
        clock = FakeClock()
        drive = RecordingDrive()
        receiver = CommandReceiver(drive, watchdog_seconds=0.5, clock=clock)

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as recv_sock:
            recv_sock.bind(("127.0.0.1", 0))
            recv_sock.settimeout(1.0)
            port = recv_sock.getsockname()[1]

            with CommandSender("127.0.0.1", port) as sender:
                commander = GestureCommander(sender, heartbeat_interval=0.1, clock=clock)
                commander.update(gesture_to_command("left"))
                payload, addr = recv_sock.recvfrom(512)
                self.assertTrue(receiver.receive(decode_packet(payload), addr))
                self.assertEqual(drive.outputs[-1], MotorSpeeds(-TURN_SPEED, TURN_SPEED))

                clock.advance(0.1)
                commander.update(gesture_to_command("right"))
                payload, addr = recv_sock.recvfrom(512)
                self.assertTrue(receiver.receive(decode_packet(payload), addr))
                self.assertEqual(drive.outputs[-1], MotorSpeeds(TURN_SPEED, -TURN_SPEED))

                commander.update(gesture_to_command("none"))
                for _ in range(3):
                    payload, addr = recv_sock.recvfrom(512)
                    self.assertFalse(receiver.receive(decode_packet(payload), addr))
                self.assertEqual(drive.outputs[-1], STOP)
                self.assertTrue(receiver.timed_out)

    def test_cli_defaults_and_overrides(self):
        args = parse_arguments(["--host", "127.0.0.1", "--port", "55005", "--camera", "2", "--no-display"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 55005)
        self.assertEqual(args.camera, 2)
        self.assertTrue(args.no_display)


if __name__ == "__main__":
    unittest.main()
