#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Test fixture for the centroidal angular momentum task."""

import unittest

import numpy as np
import pinocchio as pin
from robot_descriptions.loaders.pinocchio import load_robot_description

from pink import Configuration
from pink.tasks import MinCAMTask


class TestMinCAMTask(unittest.TestCase):
    """Test consistency of the centroidal angular momentum task."""

    def setUp(self):
        """Prepare a seven degree of freedom robot model."""
        robot = load_robot_description("panda_description", root_joint=None)
        self.configuration = Configuration(robot.model, robot.data, robot.q0)

    def test_task_repr(self):
        """String representation reports the task cost."""
        task = MinCAMTask(cost=1.0)
        self.assertIn("cost=", repr(task))

    def test_compute_error_is_zero(self):
        """The task always targets zero centroidal angular momentum."""
        task = MinCAMTask(cost=1.0)
        error = task.compute_error(self.configuration)
        self.assertEqual(error.shape, (3,))
        self.assertTrue(np.array_equal(error, np.zeros(3)))

    def test_jacobian_maps_velocity_to_angular_momentum(self):
        """The Jacobian matches Pinocchio's direct momentum computation."""
        task = MinCAMTask(cost=1.0)
        jacobian = task.compute_jacobian(self.configuration)
        velocity = np.linspace(-0.7, 0.9, self.configuration.model.nv)

        data = self.configuration.model.createData()
        momentum = pin.computeCentroidalMomentum(
            self.configuration.model,
            data,
            self.configuration.q,
            velocity,
        )

        self.assertEqual(jacobian.shape, (3, self.configuration.model.nv))
        self.assertTrue(np.allclose(jacobian @ velocity, momentum.angular))

    def test_unit_cost_qp_objective(self):
        """Unit cost gives the squared angular momentum objective."""
        task = MinCAMTask(cost=1.0)
        jacobian = task.compute_jacobian(self.configuration)
        hessian, linear = task.compute_qp_objective(self.configuration)
        self.assertTrue(np.allclose(jacobian.T @ jacobian, hessian))
        self.assertTrue(np.allclose(linear, 0.0))

    def test_anisotropic_cost(self):
        """A vector cost weights angular momentum axes independently."""
        cost = np.array([1.0, 2.0, 3.0])
        task = MinCAMTask(cost=cost)
        jacobian = task.compute_jacobian(self.configuration)
        hessian, _ = task.compute_qp_objective(self.configuration)
        weighted_jacobian = np.diag(cost) @ jacobian
        self.assertTrue(
            np.allclose(weighted_jacobian.T @ weighted_jacobian, hessian)
        )

    def test_cost_must_be_nonnegative(self):
        """Negative scalar or per-axis costs raise an assertion error."""
        with self.assertRaises(AssertionError):
            MinCAMTask(cost=-1.0)
        with self.assertRaises(AssertionError):
            MinCAMTask(cost=[1.0, -1.0, 1.0])

    def test_cost_vector_must_have_three_components(self):
        """Anisotropic costs must specify each angular momentum axis."""
        with self.assertRaises(AssertionError):
            MinCAMTask(cost=[1.0, 2.0])
