"""Translate a logical command into left/right motor speeds.

This module deliberately has no hardware imports. Dry-run tests cannot start
motors. These values are starting points for later physical calibration.
"""

import logging
from typing import NamedTuple

from common.protocol import CommandName


class MotorSpeeds(NamedTuple):
    left: float
    right: float


STOP = MotorSpeeds(0.0, 0.0)
COMMAND_SPEEDS = {
    (CommandName.FORWARD, 1): MotorSpeeds(0.25, 0.25),
    (CommandName.FORWARD, 2): MotorSpeeds(0.50, 0.50),
    (CommandName.BACKWARD, 1): MotorSpeeds(-0.25, -0.25),
    (CommandName.LEFT, 1): MotorSpeeds(0.15, 0.40),
    (CommandName.RIGHT, 1): MotorSpeeds(0.40, 0.15),
    (CommandName.STOP, None): STOP,
}


def motor_speeds(command):
    return COMMAND_SPEEDS[(command.name, command.speed)]


class DryRunDrive(object):
    """Implement the same output boundary as a future hardware drive."""

    def __init__(self):
        self._logger = logging.getLogger("jetbot.dry-run.drive")
        self._speeds = None

    def set_motors(self, speeds):
        if speeds != self._speeds:
            self._logger.info("MOTOR SIMULATION left=%.2f right=%.2f", speeds.left, speeds.right)
        self._speeds = speeds

    def stop(self):
        self.set_motors(STOP)
