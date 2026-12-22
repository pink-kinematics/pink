#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Centroidal angular momentum minimization task."""

from typing import Sequence, Union

import numpy as np
import pinocchio as pin

from ..configuration import Configuration
from ..exceptions import TaskDefinitionError
from .task import Task


class MinCAMTask(Task):
    r"""Minimize the centroidal angular momentum of a robot.

    The task adds a soft objective on the robot's angular momentum about its
    center of mass. Pinocchio's centroidal map expresses the linear and
    angular momentum components in a frame centered at the center of mass and
    aligned with the world frame. It can be combined with other IK tasks to
    select motions with lower centroidal angular momentum.
    """

    def __init__(
        self, cost: Union[float, Sequence[float], np.ndarray]
    ) -> None:
        r"""Initialize the centroidal angular momentum task.

        Args:
            cost: Contribution of centroidal angular momentum to the
                normalized cost, in :math:`[\mathrm{cost}] [\mathrm{s}] /
                [\mathrm{kg} \mathrm{m}^2]`. If this is a vector, the cost is
                anisotropic and each coordinate corresponds to an axis of the
                world-aligned centroidal frame.
        """
        super().__init__(cost=np.ones(3), gain=1.0, lm_damping=0.0)
        self.set_cost(cost)

    def set_cost(
        self, cost: Union[float, Sequence[float], np.ndarray]
    ) -> None:
        r"""Set a new cost for all three angular momentum coordinates.

        Args:
            cost: Contribution of centroidal angular momentum to the
                normalized cost, in :math:`[\mathrm{cost}] [\mathrm{s}] /
                [\mathrm{kg} \mathrm{m}^2]`. A vector assigns a separate cost
                to each axis of the world-aligned centroidal frame.
        """
        if not isinstance(self.cost, np.ndarray):
            raise TaskDefinitionError(
                "MinCAM task cost should be a vector, "
                f"currently cost={self.cost}"
            )
        if np.isscalar(cost):
            assert cost >= 0.0
            self.cost[:] = cost
            return

        cost_vector = np.asarray(cost, dtype=float)
        assert cost_vector.shape == (3,), (
            "MinCAM task cost must be a scalar or a 3D vector, "
            f"got shape {cost_vector.shape}"
        )
        assert np.all(cost_vector >= 0.0)
        self.cost[:] = cost_vector

    def compute_error(self, configuration: Configuration) -> np.ndarray:
        r"""Return the zero angular momentum target.

        Args:
            configuration: Robot configuration :math:`q`.

        Returns:
            Zero angular momentum target :math:`e(q)`.
        """
        del configuration
        return np.zeros(3)

    def compute_jacobian(self, configuration: Configuration) -> np.ndarray:
        r"""Compute the map from generalized velocity to angular momentum.

        Args:
            configuration: Robot configuration :math:`q`.

        Returns:
            Angular part of the centroidal momentum matrix :math:`J(q)`, which
            maps generalized velocity to angular momentum.
        """
        pin.computeCentroidalMap(
            configuration.model, configuration.data, configuration.q
        )
        return configuration.data.Ag[3:6, :].copy()

    def __repr__(self) -> str:
        """Human-readable representation of the task."""
        return f"MinCAMTask(cost={self.cost})"
