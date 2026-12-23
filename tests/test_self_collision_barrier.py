#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for position barrier limit."""

import os
import unittest

import numpy as np
import pinocchio as pin
from robot_descriptions.iiwa14_description import PACKAGE_PATH, REPOSITORY_PATH

from pink import Configuration, solve_ik
from pink.barriers import SelfCollisionBarrier
from pink.exceptions import InvalidCollisionPairs, NegativeMinimumDistance
from pink.tasks import PostureTask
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


class TestSelfCollisionBarrierInCollision(unittest.TestCase):
    """Test the barrier on a sphere that can go through another one."""

    def setUp(self):
        """Prepare a sphere translating in a plane next to a fixed one."""
        urdf = """
        <robot name="two_spheres">
          <link name="fixed">
            <collision>
              <geometry><sphere radius="0.1"/></geometry>
            </collision>
          </link>
          <link name="carriage"/>
          <link name="moving">
            <collision>
              <geometry><sphere radius="0.1"/></geometry>
            </collision>
          </link>
          <joint name="joint_x" type="prismatic">
            <parent link="fixed"/>
            <child link="carriage"/>
            <axis xyz="1 0 0"/>
            <limit lower="-1.0" upper="1.0" effort="1.0" velocity="1.0"/>
          </joint>
          <joint name="joint_y" type="prismatic">
            <parent link="carriage"/>
            <child link="moving"/>
            <axis xyz="0 1 0"/>
            <limit lower="-1.0" upper="1.0" effort="1.0" velocity="1.0"/>
          </joint>
        </robot>
        """
        self.model = pin.buildModelFromXML(urdf)
        self.collision_model = pin.buildGeomFromUrdfString(
            self.model, urdf, pin.GeometryType.COLLISION
        )
        self.collision_data = process_collision_pairs(
            self.model, self.collision_model
        )
        # Unit vector from the fixed sphere to the moving one
        self.direction = np.array([0.6, 0.8])

    def get_configuration(self, distance: float) -> Configuration:
        """Get the configuration for a signed distance between spheres."""
        return Configuration(
            self.model,
            self.model.createData(),
            (0.2 + distance) * self.direction,
            collision_model=self.collision_model,
            collision_data=self.collision_data,
        )

    def test_jacobian(self):
        """Distance increases along the direction between sphere centers."""
        barrier = SelfCollisionBarrier(n_collision_pairs=1, d_min=0.02)
        for distance in [0.01, 1e-7, 0.0, -1e-7, -0.01]:
            with self.subTest(distance=distance):
                configuration = self.get_configuration(distance)
                h = barrier.compute_barrier(configuration)
                J = barrier.compute_jacobian(configuration)
                np.testing.assert_allclose(h, [distance - 0.02], atol=1e-12)
                np.testing.assert_allclose(J, [self.direction], atol=1e-6)

    def test_recover_from_collision(self):
        """Spheres in collision move apart until the minimum distance."""
        barrier = SelfCollisionBarrier(
            n_collision_pairs=1, gain=10.0, d_min=0.02
        )
        dt = 0.01  # [s]
        for distance in [0.0, -1e-3, -0.01]:
            with self.subTest(distance=distance):
                configuration = self.get_configuration(distance)
                task = PostureTask(cost=1.0)
                task.set_target_from_configuration(configuration)
                for _ in range(100):
                    velocity = solve_ik(
                        configuration,
                        [task],
                        dt,
                        solver="daqp",
                        barriers=[barrier],
                    )
                    configuration.integrate_inplace(velocity, dt)
                h = barrier.compute_barrier(configuration)
                self.assertAlmostEqual(h[0], 0.0, places=5)
