"""Translate a logical command into left/right motor speeds.

Importing this module has no hardware side effects. Dry-run tests cannot start
motors; hardware access happens only when JetBotDrive is explicitly created.
These values are starting points for physical calibration.
"""

import logging
from typing import NamedTuple

from common.protocol import CommandName


class MotorSpeeds(NamedTuple):
    left: float
    right: float


STOP = MotorSpeeds(0.0, 0.0)
TURN_SPEED = 0.10
COMMAND_SPEEDS = {
    (CommandName.FORWARD, 1): MotorSpeeds(0.25, 0.25),
    (CommandName.FORWARD, 2): MotorSpeeds(0.50, 0.50),
    (CommandName.BACKWARD, 1): MotorSpeeds(-0.25, -0.25),
    (CommandName.LEFT, 1): MotorSpeeds(-TURN_SPEED, TURN_SPEED),
    (CommandName.RIGHT, 1): MotorSpeeds(TURN_SPEED, -TURN_SPEED),
    (CommandName.STOP, None): STOP,
}


def motor_speeds(command, turn_speed=None):
    if turn_speed is not None:
        if command.name == CommandName.LEFT and command.speed == 1:
            return MotorSpeeds(-turn_speed, turn_speed)
        if command.name == CommandName.RIGHT and command.speed == 1:
            return MotorSpeeds(turn_speed, -turn_speed)
    return COMMAND_SPEEDS[(command.name, command.speed)]


def _load_hardware_robot():
    """Import and instantiate NVIDIA jetbot.Robot lazily on hardware runs."""
    try:
        from jetbot import Robot
    except ImportError as error:
        raise RuntimeError(
            "Official 'jetbot.Robot' package is not available in this Python environment. "
            "Run with --hardware inside the JetBot environment where NVIDIA jetbot is installed."
        ) from error
    return Robot()


class DryRunDrive(object):
    """Implement the same output boundary as the hardware drive without motors."""

    def __init__(self):
        self._logger = logging.getLogger("jetbot.dry-run.drive")
        self._speeds = None

    def set_motors(self, speeds):
        if speeds != self._speeds:
            self._logger.info("MOTOR SIMULATION left=%.2f right=%.2f", speeds.left, speeds.right)
        self._speeds = speeds

    def stop(self):
        self.set_motors(STOP)


class JetBotDrive(object):
    """Hardware motor backend wrapping NVIDIA jetbot.Robot."""

    def __init__(self, robot=None, robot_factory=_load_hardware_robot):
        self._logger = logging.getLogger("jetbot.hardware.drive")
        self._robot = robot if robot is not None else robot_factory()
        self._speeds = None

    def set_motors(self, speeds):
        if speeds == STOP:
            if self._speeds != STOP:
                self._robot.stop()
                self._logger.info("MOTOR HARDWARE left=0.00 right=0.00")
            self._speeds = STOP
            return
        if speeds != self._speeds:
            self._robot.set_motors(speeds.left, speeds.right)
            self._logger.info("MOTOR HARDWARE left=%.2f right=%.2f", speeds.left, speeds.right)
        self._speeds = speeds

    def stop(self):
        # Always command hardware stop directly, independent of cached speeds.
        self._robot.stop()
        if self._speeds != STOP:
            self._logger.info("MOTOR HARDWARE left=0.00 right=0.00 (stop)")
        self._speeds = STOP
