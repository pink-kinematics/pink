#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Exceptions specific to Pink."""

import numpy as np
import qpsolvers


class PinkError(Exception):
    """Base class for Pink exceptions."""


class ConfigurationError(PinkError):
    """Exception raised when encountering an invalid configuration vector."""


class FrameNotFound(PinkError):
    """Exception raised when a frame is not found in the robot model."""

    def __init__(self, name: str, frames: list) -> None:
        """Create exception.

        Args:
            name: Name of the frame.
            frames: List of all robot frames.
        """
        self.name = name
        frame_names = [frame.name for frame in frames]
        self.message = (
            f'Name "{name}" is not a robot frame name in {frame_names}'
        )
        super().__init__(self.message)


class FrameNotVertical(PinkError):
    """Exception raised when a frame's z axis is not along the vertical.

    Attributes:
        frame: Name of the frame.
        tilt: Angle between the frame's z axis and the upward vertical, in
            radians.
        max_tilt: Largest allowed angle, in radians.
    """

    def __init__(self, frame: str, tilt: float, max_tilt: float) -> None:
        """Create exception.

        Args:
            frame: Name of the frame.
            tilt: Angle between the frame's z axis and the upward vertical,
                in radians.
            max_tilt: Largest allowed angle, in radians.
        """
        self.frame = frame
        self.tilt = tilt
        self.max_tilt = max_tilt
        self.message = (
            f'The z axis of frame "{frame}" is tilted '
            f"{np.rad2deg(tilt):.1f} degrees from the upward vertical, more "
            f"than the {np.rad2deg(max_tilt):.1f} degrees allowed"
        )
        super().__init__(self.message)


class InvalidCollisionPairs(PinkError):
    """IF the number of collision pairs is invalid."""


class LimitDefinitionError(PinkError):
    """Exception raised when a limit definition is ill-formed."""


class NegativeMinimumDistance(PinkError):
    """If the minimum distance in body spherical barrier is negative."""


class NoPositionLimitProvided(PinkError):
    """If neither minimum nor maximum position limits are provided."""


class NoSolutionFound(PinkError):
    """The QP solver did not find a solution to the differential IK problem."""

    def __init__(
        self,
        problem: qpsolvers.Problem,
        results: qpsolvers.Solution,
    ) -> None:
        """Create exception.

        Args:
            problem: Quadratic-programming problem, for investigation.
            results: Results returned by the backend QP solver.
        """
        super().__init__(
            "QP solver did not find a solution to the differential IK problem"
        )
        self.problem = problem
        self.results = results


class NotWithinConfigurationLimits(PinkError):
    """Exception thrown when a robot configuration violates its limits.

    Attributes:
        joint: Index of the joint in the configuration vector.
        value: Invalid value of the joint.
        lower: Minimum allowed value for this joint.
        upper: Maximum allowed value for this joint.
    """

    joint: int
    value: float
    lower: float
    upper: float

    def __init__(
        self,
        joint: int,
        value: float,
        lower: float,
        upper: float,
    ) -> None:
        """Create exception.

        Args:
            joint: Index of the joint in the configuration vector.
            value: Invalid value of the joint.
            lower: Minimum allowed value for this joint.
            upper: Maximum allowed value for this joint.
        """
        self.joint = joint
        self.value = value
        self.lower = lower
        self.upper = upper
        self.message = (
            f"Joint {joint} violates configuration limits "
            f"{lower} <= {value} <= {upper}"
        )
        super().__init__(self.message)


class TargetNotSet(PinkError):
    """Exception raised when attempting to compute with an unset target."""


class TaskDefinitionError(PinkError):
    """Exception raised when a task definition is ill-formed."""


class TaskJacobianNotSet(PinkError):
    """Exception raised when attempting to compute without a task Jacobian."""
