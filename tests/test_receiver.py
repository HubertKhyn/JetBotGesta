import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from common.protocol import Command, CommandName, Envelope, new_session_id
from jetbot.controller import STOP, TURN_SPEED, DryRunDrive, JetBotDrive, MotorSpeeds, motor_speeds
from jetbot.receiver import CommandReceiver, run


class FakeClock(object):
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RecordingDrive(object):
    def __init__(self):
        self.outputs = []
        self.stop_requests = 0

    def set_motors(self, speeds):
        self.outputs.append(speeds)

    def stop(self):
        self.stop_requests += 1
        self.set_motors(STOP)


class ControlSurfaceTests(unittest.TestCase):
    def test_motor_mapping_turns_in_place_slowly(self):
        self.assertEqual(motor_speeds(Command(CommandName.FORWARD, 1)), MotorSpeeds(0.25, 0.25))
        self.assertEqual(motor_speeds(Command(CommandName.FORWARD, 2)), MotorSpeeds(0.50, 0.50))
        self.assertEqual(motor_speeds(Command(CommandName.BACKWARD, 1)), MotorSpeeds(-0.25, -0.25))
        self.assertEqual(TURN_SPEED, 0.10)
        self.assertEqual(motor_speeds(Command(CommandName.LEFT, 1)), MotorSpeeds(-TURN_SPEED, TURN_SPEED))
        self.assertEqual(motor_speeds(Command(CommandName.RIGHT, 1)), MotorSpeeds(TURN_SPEED, -TURN_SPEED))
        self.assertEqual(motor_speeds(Command(CommandName.LEFT, 1), turn_speed=0.14), MotorSpeeds(-0.14, 0.14))
        self.assertEqual(motor_speeds(Command(CommandName.RIGHT, 1), turn_speed=0.14), MotorSpeeds(0.14, -0.14))
        self.assertEqual(motor_speeds(Command(CommandName.STOP, None)), STOP)

    def test_dry_run_has_no_hardware_dependency_and_initializes_safely(self):
        drive = DryRunDrive()
        drive.stop()
        self.assertEqual(drive._speeds, STOP)

    def test_hardware_drive_deduplicates_motion_and_always_stops(self):
        robot = Mock()
        drive = JetBotDrive(robot=robot)
        drive.set_motors(MotorSpeeds(-TURN_SPEED, TURN_SPEED))
        drive.set_motors(MotorSpeeds(-TURN_SPEED, TURN_SPEED))
        robot.set_motors.assert_called_once_with(-TURN_SPEED, TURN_SPEED)
        drive.set_motors(STOP)
        drive.set_motors(STOP)
        self.assertEqual(robot.stop.call_count, 1)
        # Explicit stop() must always reach hardware even when already stopped.
        drive.stop()
        self.assertEqual(robot.stop.call_count, 2)

    def test_receiver_script_loads_official_jetbot_package_without_shadowing(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = Path(tmpdir) / "jetbot"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text(
                "class Robot:\n"
                "    def set_motors(self, left, right): pass\n"
                "    def stop(self): pass\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = tmpdir
            script = (
                "import sys; sys.path.insert(0, {script_dir!r}); "
                "sys.path.insert(0, {repo_root!r}); "
                "import receiver; drive = receiver.JetBotDrive(); drive.stop()"
            ).format(script_dir=str(repo_root / "jetbot"), repo_root=str(repo_root))
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_receiver_initialization_directly_requests_stop(self):
        drive = RecordingDrive()
        receiver = CommandReceiver(drive)
        self.assertEqual(drive.stop_requests, 1)
        self.assertEqual(drive.outputs, [STOP])
        self.assertEqual(receiver.current, Command(CommandName.STOP, None))


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.drive = RecordingDrive()
        self.receiver = CommandReceiver(self.drive, watchdog_seconds=0.5, clock=self.clock)
        self.session = new_session_id()
        self.address = ("192.168.55.10", 40000)

    def command(self, name=CommandName.FORWARD, speed=1, sequence=1, session=None, address=None):
        return self.receiver.receive(
            Envelope(session or self.session, sequence, Command(name, speed)),
            address or self.address,
        )

    def assert_stopped_with_cleared_session(self):
        self.assertEqual(self.receiver.current.name, CommandName.STOP)
        self.assertEqual(self.drive.outputs[-1], STOP)
        self.assertIsNone(self.receiver.active_session)
        self.assertIsNone(self.receiver.sender_address)
        self.assertIsNone(self.receiver.last_contact)
        self.assertTrue(self.receiver.timed_out)

    def test_movement_and_watchdog_timeout(self):
        self.assertTrue(self.command())
        self.assertFalse(self.receiver.check_timeout())
        self.clock.advance(0.49)
        self.assertFalse(self.receiver.check_timeout())
        self.assertEqual(self.receiver.current.name, CommandName.FORWARD)
        self.clock.advance(0.01)
        self.assertTrue(self.receiver.check_timeout())
        self.assert_stopped_with_cleared_session()
        self.assertFalse(self.receiver.check_timeout())

    def test_other_session_stop_is_safe_without_renewing_watchdog(self):
        self.command(speed=2)
        other = new_session_id()
        self.clock.advance(0.30)
        self.assertFalse(self.command(CommandName.STOP, None, 20, other, ("192.168.55.11", 40000)))
        self.assert_stopped_with_cleared_session()
        self.clock.advance(0.20)
        self.assertFalse(self.receiver.check_timeout())

    def test_active_sender_address_is_pinned_and_expires(self):
        self.command()
        changed_address = (self.address[0], self.address[1] + 1)
        self.clock.advance(0.30)
        self.assertFalse(self.command(sequence=2, address=changed_address))
        self.assertEqual(self.receiver.last_sequence, 1)
        self.clock.advance(0.20)
        self.receiver.check_timeout()
        self.assert_stopped_with_cleared_session()

    def test_out_of_order_movement_is_ignored_without_heartbeat(self):
        self.command(speed=2)
        self.clock.advance(0.30)
        self.assertFalse(self.command(speed=1, sequence=1))
        self.assertEqual(self.receiver.current.speed, 2)
        self.clock.advance(0.20)
        self.receiver.check_timeout()
        self.assert_stopped_with_cleared_session()

    def test_stop_is_immediate_and_never_arms_sender(self):
        self.command()
        self.assertFalse(self.command(CommandName.STOP, None, 2))
        self.assert_stopped_with_cleared_session()
        self.assertFalse(self.command(CommandName.STOP, 1, 3))

    def test_late_stop_is_safe_but_does_not_arm_old_sender(self):
        self.command(sequence=10)
        self.assertFalse(self.command(CommandName.STOP, None, 9))
        self.assert_stopped_with_cleared_session()
        self.assertFalse(self.command(CommandName.STOP, None, 1, new_session_id()))
        self.assertTrue(self.command(CommandName.FORWARD, 1, 1, new_session_id()))

    def test_new_session_cannot_take_over_live_movement(self):
        self.command()
        self.clock.advance(0.25)
        other = new_session_id()
        self.assertFalse(self.command(sequence=1, session=other))
        self.assertEqual(self.receiver.active_session, self.session)
        self.assertEqual(self.receiver.current.name, CommandName.FORWARD)
        self.clock.advance(0.25)
        self.receiver.check_timeout()
        self.assertTrue(self.command(CommandName.LEFT, 1, 1, other))
        self.assertEqual(self.receiver.active_session, other)

    def test_repeated_trigger_timeout_is_idempotent_during_run(self):
        self.command()
        self.clock.advance(0.6)
        self.receiver.check_timeout()
        self.receiver.check_timeout()
        self.assertEqual(self.drive.outputs.count(STOP), 2)

    def test_shutdown_always_requests_drive_stop(self):
        self.assertEqual(self.drive.stop_requests, 1)
        self.receiver.stop()
        self.assertEqual(self.drive.stop_requests, 2)
        self.assert_stopped_with_cleared_session()
        self.receiver.stop()
        self.assertEqual(self.drive.stop_requests, 3)

    def test_shutdown_releases_a_live_sender(self):
        self.command()
        self.assertEqual(self.receiver.active_session, self.session)
        self.receiver.stop()
        self.assertEqual(self.drive.stop_requests, 2)
        self.assert_stopped_with_cleared_session()
        other = new_session_id()
        self.assertTrue(self.command(session=other, address=("192.168.55.12", 40000)))
        self.assertEqual(self.receiver.active_session, other)

    def test_null_and_invalid_watchdog(self):
        for value in (0, -0.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CommandReceiver(self.drive, watchdog_seconds=value)

    def test_invalid_turn_speed_rejected(self):
        for value in (0, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CommandReceiver(self.drive, turn_speed=value)

    def test_poll_interval_cannot_exceed_half_the_watchdog(self):
        receiver = CommandReceiver(RecordingDrive(), watchdog_seconds=0.05, clock=self.clock)
        sock = Mock()
        sock.getsockname.return_value = ("127.0.0.1", 5005)
        sock.recvfrom.side_effect = KeyboardInterrupt
        self.assertEqual(run(["--watchdog", "0.05"], sock=sock, receiver=receiver,
                             poll_seconds=0.5), 0)
        sock.settimeout.assert_called_once_with(0.025)
        sock.close.assert_called_once_with()
        self.assertEqual(receiver.drive.stop_requests, 2)

    def test_unbound_windows_socket_oserror_on_getsockname_still_binds(self):
        receiver = CommandReceiver(RecordingDrive(), watchdog_seconds=0.5, clock=self.clock)
        sock = Mock()
        # Simulate Windows Winsock WinError 10022 before bind(), then valid address after bind().
        sock.getsockname.side_effect = [OSError(10022, "Invalid argument"), ("127.0.0.1", 5005)]
        sock.recvfrom.side_effect = KeyboardInterrupt
        self.assertEqual(run(["--host", "127.0.0.1"], sock=sock, receiver=receiver), 0)
        sock.bind.assert_called_once_with(("127.0.0.1", 5005))
        sock.close.assert_called_once_with()

    def test_udp_connection_reset_on_windows_does_not_crash_receiver(self):
        receiver = CommandReceiver(RecordingDrive(), watchdog_seconds=0.5, clock=self.clock)
        sock = Mock()
        sock.getsockname.return_value = ("127.0.0.1", 5005)
        sock.recvfrom.side_effect = [ConnectionResetError(10054, "Reset"), KeyboardInterrupt]
        self.assertEqual(run(["--host", "127.0.0.1"], sock=sock, receiver=receiver), 0)
        self.assertEqual(sock.recvfrom.call_count, 2)
        sock.close.assert_called_once_with()

    def test_legacy_text_cannot_start_movement(self):
        self.assertFalse(self.command(session="legacy"))
        self.assert_stopped_with_cleared_session()


if __name__ == "__main__":
    unittest.main()
