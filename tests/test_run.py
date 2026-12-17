import math
import socket
import unittest
from types import SimpleNamespace

from common.protocol import Command, CommandName, decode_packet
from jetbot.controller import STOP, TURN_SPEED, MotorSpeeds
from jetbot.receiver import CommandReceiver
from pc.env_check import check_pc_ml_environment
from pc.landmarks import normalize_landmarks
from pc.run import GestureCommander, GestureSmoother, compute_window_size, gesture_to_command, parse_arguments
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
        smoother.reset()
        self.assertEqual(smoother.update("stop"), "stop")

    def test_commander_disarmed_blocks_motion_and_disarming_sends_stop_burst(self):
        clock = FakeClock()
        sender = RecordingSender()
        commander = GestureCommander(sender, heartbeat_interval=0.1, stop_burst=3, clock=clock, armed=False)

        self.assertFalse(commander.armed)
        self.assertFalse(commander.update(Command(CommandName.FORWARD, 1)))
        self.assertEqual(sender.sent, [])

        # Arming allows movement on the next update.
        self.assertTrue(commander.toggle_armed())
        self.assertTrue(commander.update(Command(CommandName.LEFT, 1)))
        self.assertEqual(sender.sent, [Command(CommandName.LEFT, 1)])

        # Disarming immediately sends a 3-packet STOP burst and blocks further movement.
        clock.advance(0.05)
        self.assertFalse(commander.toggle_armed())
        self.assertEqual(sender.sent[-3:], [Command(CommandName.STOP, None)] * 3)
        clock.advance(0.2)
        self.assertFalse(commander.update(Command(CommandName.RIGHT, 1)))
        self.assertEqual(len(sender.sent), 4)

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
        defaults = parse_arguments([])
        self.assertFalse(defaults.armed)
        self.assertAlmostEqual(defaults.display_scale, 1.5)
        self.assertFalse(defaults.fullscreen)
        self.assertFalse(defaults.draw_landmarks)
        args = parse_arguments([
            "--host", "127.0.0.1", "--port", "55005", "--camera", "2",
            "--armed", "--display-scale", "2.0", "--fullscreen", "--draw-landmarks", "--no-display",
        ])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 55005)
        self.assertEqual(args.camera, 2)
        self.assertTrue(args.armed)
        self.assertAlmostEqual(args.display_scale, 2.0)
        self.assertTrue(args.fullscreen)
        self.assertTrue(args.draw_landmarks)
        self.assertTrue(args.no_display)
        self.assertEqual(compute_window_size(1280, 480, 1.5), (1920, 720))
        with self.assertRaises(ValueError):
            compute_window_size(1280, 480, 0)

    def test_normalize_landmarks_is_aspect_ratio_scale_and_translation_invariant(self):
        # Same physical hand shape in pixel coordinates placed inside a portrait
        # (1088x1920) frame vs a shifted/scaled landscape (1280x720) webcam frame.
        base_px = [(100.0, 200.0, 0.0), (140.0, 120.0, -10.0), (160.0, 40.0, -20.0)]

        def make_landmarks(points_px, width, height):
            return SimpleNamespace(
                landmark=[
                    SimpleNamespace(x=px / width, y=py / height, z=pz / width)
                    for px, py, pz in points_px
                ]
            )

        portrait = make_landmarks(base_px, 1088, 1920)
        landscape_shifted_scaled = make_landmarks(
            [(px * 1.5 + 300.0, py * 1.5 + 50.0, pz * 1.5 - 5.0) for px, py, pz in base_px],
            1280,
            720,
        )
        vec_portrait = normalize_landmarks(portrait, 1088, 1920)
        vec_landscape = normalize_landmarks(landscape_shifted_scaled, 1280, 720)
        self.assertEqual(len(vec_portrait), 9)
        for a, b in zip(vec_portrait, vec_landscape):
            self.assertAlmostEqual(a, b, places=5)

    def test_normalize_landmarks_preserves_unit_scale_under_45_degree_rotation(self):
        # A 45-degree tilt must keep the maximum Euclidean distance normalized to 1.
        angle = math.radians(45.0)
        rotated = SimpleNamespace(
            landmark=[
                SimpleNamespace(x=0.5, y=0.5, z=0.0),
                SimpleNamespace(
                    x=0.5 + 0.2 * math.cos(angle),
                    y=0.5 - 0.2 * math.sin(angle),
                    z=0.0,
                ),
            ]
        )
        vec = normalize_landmarks(rotated, 1000, 1000)
        dist = math.sqrt(vec[3] ** 2 + vec[4] ** 2 + vec[5] ** 2)
        self.assertAlmostEqual(dist, 1.0, places=4)

    def test_normalize_landmarks_rejects_invalid_dimensions(self):
        sample = SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=0.5, z=0.0)])
        with self.assertRaises(ValueError):
            normalize_landmarks(sample, 0, 480)
        with self.assertRaises(ValueError):
            normalize_landmarks(sample, 640, -1)

    def test_pc_ml_environment_rejects_python_314_and_310(self):
        for bad_version in ((3, 14, 10), (3, 13, 0), (3, 10, 12)):
            with self.assertRaisesRegex(RuntimeError, "Unsupported Python"):
                check_pc_ml_environment(
                    required_modules=(),
                    version_info=bad_version,
                    executable="/usr/bin/python3",
                )

    def test_pc_ml_environment_reports_missing_packages_and_missing_mp_solutions(self):
        def fake_missing_importer(name):
            raise ImportError(name)

        with self.assertRaisesRegex(RuntimeError, "Missing required PC package"):
            check_pc_ml_environment(
                required_modules=("cv2", "mediapipe"),
                version_info=(3, 12, 14),
                executable="/usr/bin/python3.12",
                import_module=fake_missing_importer,
            )

        def fake_modern_mediapipe_importer(name):
            if name == "mediapipe":
                return SimpleNamespace(__version__="0.10.32")
            return SimpleNamespace()

        with self.assertRaisesRegex(RuntimeError, "mp\\.solutions"):
            check_pc_ml_environment(
                required_modules=("cv2", "mediapipe"),
                version_info=(3, 12, 14),
                executable="/usr/bin/python3.12",
                import_module=fake_modern_mediapipe_importer,
            )

    def test_pc_ml_environment_accepts_python_312_with_valid_modules(self):
        fake_modules = {
            "cv2": SimpleNamespace(__version__="4.11.0"),
            "mediapipe": SimpleNamespace(__version__="0.10.21", solutions=SimpleNamespace()),
        }
        loaded = check_pc_ml_environment(
            required_modules=("cv2", "mediapipe"),
            version_info=(3, 12, 14),
            executable="/repo/.venv/bin/python",
            import_module=fake_modules.__getitem__,
        )
        self.assertIn("mediapipe", loaded)


if __name__ == "__main__":
    unittest.main()
