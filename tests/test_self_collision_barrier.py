#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for position barrier limit."""

import os
import unittest

try:
    import coal
except ImportError:  # Pinocchio < 3.5
    import hppfcl as coal

import numpy as np
import pinocchio as pin
from robot_descriptions.iiwa14_description import PACKAGE_PATH, REPOSITORY_PATH

from pink import Configuration
from pink.barriers import SelfCollisionBarrier
from pink.exceptions import InvalidCollisionPairs, NegativeMinimumDistance
from pink.utils import process_collision_pairs


class TestSelfCollisionBarrier(unittest.TestCase):
    """Testing position barrier limit."""

    def setUp(self):
        """Set test fixture up."""
        urdf_path = os.path.join(
            PACKAGE_PATH, "urdf", "iiwa14_spheres_collision.urdf"
        )
        self.robot = pin.RobotWrapper.BuildFromURDF(
            urdf_path, package_dirs=[os.path.dirname(REPOSITORY_PATH)]
        )

        self.non_colliding_objects_pair_id = 5
        self.q0 = np.zeros(self.robot.model.nq)
        self.robot.collision_data = process_collision_pairs(
            self.robot.model, self.robot.collision_model
        )
        self.configuration = Configuration(
            self.robot.model,
            self.robot.data,
            self.q0,
            collision_model=self.robot.collision_model,
            collision_data=self.robot.collision_data,
        )

    def test_invalid_distance(self):
        """Raise an error when the robot body is not found."""
        with self.assertRaises(NegativeMinimumDistance):
            SelfCollisionBarrier(n_collision_pairs=10, d_min=-1)

    def test_invalid_collision_pairs(self):
        """Raise an error when the robot body is not found."""
        with self.assertRaises(InvalidCollisionPairs):
            SelfCollisionBarrier(n_collision_pairs=-1, d_min=0.02)
        with self.assertRaises(InvalidCollisionPairs):
            SelfCollisionBarrier(
                n_collision_pairs=len(
                    self.robot.collision_model.collisionPairs
                )
                + 5,
                d_min=0.02,
            ).compute_barrier(self.configuration)

    def test_dimension(self):
        """Check dimensions of configuration limit projection."""
        # The dimension of the barrier depends on the number of collision pairs
        self.assertEqual(
            SelfCollisionBarrier(
                n_collision_pairs=10,
                d_min=0.02,
            ).dim,
            10,
        )
        self.assertEqual(
            SelfCollisionBarrier(
                n_collision_pairs=len(
                    self.robot.collision_model.collisionPairs
                ),
                d_min=0.02,
            ).dim,
            len(self.robot.collision_model.collisionPairs),
        )

    def test_gains(self):
        """Check gains of configuration limit projection."""
        # One limit, scalar gain
        self.assertEqual(
            SelfCollisionBarrier(
                n_collision_pairs=10,
                d_min=0.02,
            ).gain.shape,
            (10,),
        )

    def test_jacobians(self):
        """Test that shapes of jacobians in all barriers are correct."""
        barrier = SelfCollisionBarrier(
            n_collision_pairs=len(self.robot.collision_model.collisionPairs),
            d_min=0.02,
        )
        J = barrier.compute_jacobian(self.configuration)
        self.assertEqual(J.ndim, 2)
        self.assertEqual(
            J.shape[0], len(self.robot.collision_model.collisionPairs)
        )

    def test_positive_when_in_safety_zone(self):
        """Check that the barrier is positive when in the safety zone."""
        barrier = SelfCollisionBarrier(
            n_collision_pairs=len(self.robot.collision_model.collisionPairs),
            d_min=0.02,
        )
        h = barrier.compute_barrier(self.configuration)
        self.assertTrue(np.all(h[self.non_colliding_objects_pair_id] > 0))

    def test_negative_when_out_of_safety_zone(self):
        """Test that the barrier is negative when out of the safety zone."""
        barrier = SelfCollisionBarrier(
            n_collision_pairs=len(self.robot.collision_model.collisionPairs),
            d_min=0.02,
        )
        # See https://github.com/pink-kinematics/pink/pull/129 for an
        # illustration of this test configuration
        q_test = np.zeros(self.robot.model.nq)
        q_test[1] = 2.0
        q_test[3] = -2.5
        configuration = Configuration(
            self.robot.model,
            self.robot.data,
            q_test,
            collision_model=self.robot.collision_model,
            collision_data=self.robot.collision_data,
        )
        h = barrier.compute_barrier(configuration)
        self.assertTrue(np.min(h) < 0)  # there is a collision

    def test_closest_collision_pairs(self):
        """Test that the closest collision pairs are considered if number of
        collision pairs is less than actual number of collision pairs
        """
        barrier = SelfCollisionBarrier(
            n_collision_pairs=5,
            d_min=0.02,
        )
        h = barrier.compute_barrier(self.configuration)
        distances = np.array(
            [
                self.configuration.collision_data.distanceResults[
                    k
                ].min_distance
                - 0.02
                for k in range(
                    len(self.configuration.collision_model.collisionPairs)
                )
            ]
        )
        for h_i in h:
            self.assertTrue(np.sum(distances < h_i) < barrier.dim)

    def test_world_fixed_obstacle(self):
        """Check barrier values and Jacobian for a world-fixed obstacle."""
        model = self.robot.model
        obstacle_joint = 0  # universe
        collision_model = pin.GeometryModel()
        robot_sphere = collision_model.addGeometryObject(
            pin.GeometryObject(
                "robot_sphere",
                model.njoints - 1,
                pin.SE3.Identity(),
                coal.Sphere(0.05),
            )
        )
        obstacle = collision_model.addGeometryObject(
            pin.GeometryObject(
                "obstacle",
                obstacle_joint,
                pin.SE3(np.eye(3), np.array([0.6, 0.2, 0.5])),
                coal.Sphere(0.1),
            )
        )
        collision_model.addCollisionPair(
            pin.CollisionPair(robot_sphere, obstacle)
        )
        q = np.array([0.1, 0.4, -0.2, -0.8, 0.3, 0.5, 0.1])
        configuration = Configuration(
            model,
            model.createData(),
            q,
            collision_model=collision_model,
            collision_data=collision_model.createData(),
        )
        barrier = SelfCollisionBarrier(n_collision_pairs=1, d_min=0.02)
        self.assertGreater(barrier.compute_barrier(configuration)[0], 0.0)

        J = barrier.compute_jacobian(configuration)
        self.assertGreater(np.linalg.norm(J), 1e-2)
        eps = 1e-6
        J_finite = np.zeros_like(J)
        for i in range(model.nv):
            step = np.zeros(model.nv)
            step[i] = eps
            configuration.update(pin.integrate(model, q, step))
            h_plus = barrier.compute_barrier(configuration)
            configuration.update(pin.integrate(model, q, -step))
            h_minus = barrier.compute_barrier(configuration)
            J_finite[:, i] = (h_plus - h_minus) / (2 * eps)
        np.testing.assert_allclose(J, J_finite, atol=1e-6)
