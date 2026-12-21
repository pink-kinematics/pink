#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that should pass for all barriers."""

import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin
from robot_descriptions.loaders.pinocchio import load_robot_description

from pink import Configuration
from pink.barriers import BodySphericalBarrier, PositionBarrier


class TestBarrier(unittest.TestCase):
    """Tests that should pass for all barriers."""

    def setUp(self):
        """Set up test fixtures."""

        self.robot = load_robot_description(
            "upkie_description", root_joint=pin.JointModelFreeFlyer()
        )
        self.conf = Configuration(
            self.robot.model,
            self.robot.data,
            q=np.zeros(self.robot.nq),
        )
        self.dt = 1e-3  # [s]

    def test_diff_form_dimensions(self):
        """Velocity barrier dimension is the number of bounded joints."""
        for barrier in [
            PositionBarrier("left_hip", p_min=np.zeros(3), p_max=np.zeros(3))
        ]:
            H, c = barrier.compute_qp_objective(self.conf)
            G, h = barrier.compute_qp_inequalities(self.conf, self.dt)
            self.assertEqual(H.shape[0], self.robot.nv)
            self.assertEqual(H.shape[1], self.robot.nv)
            self.assertEqual(c.shape[0], self.robot.nv)
            self.assertEqual(G.shape[0], barrier.dim)
            self.assertEqual(G.shape[1], self.robot.nv)

    def test_barrier_value_dimension(self):
        """Test tha shape of value in all barriers is correct."""

        for barrier in [
            PositionBarrier("left_hip", p_min=np.zeros(3), p_max=np.zeros(3))
        ]:
            v = barrier.compute_barrier(self.conf)
            self.assertEqual(v.shape[0], barrier.dim)

    def test_barrier_jacobians_dimension(self):
        """Test that shapes of jacobians in all barriers are correct."""

        for barrier in [
            PositionBarrier("left_hip", p_min=np.zeros(3), p_max=np.zeros(3))
        ]:
            J = barrier.compute_jacobian(self.conf)
            self.assertEqual(J.shape[0], barrier.dim)
            self.assertEqual(J.shape[1], self.robot.nv)

    def test_barrier_without_penalty_weight(self):
        """Test that objective is zero if no penalty weight is provided."""
        for barrier in [
            PositionBarrier("left_hip", p_min=np.zeros(3), p_max=np.zeros(3))
        ]:
            H, c = barrier.compute_qp_objective(self.conf)
            self.assertTrue(np.allclose(H, 0))
            self.assertTrue(np.allclose(c, 0))

    def test_barrier_penalty_weight(self):
        """Test that objective is non-zeros, if penalty weight is provided."""
        for barrier in [
            PositionBarrier(
                "left_hip",
                p_min=np.zeros(3),
                p_max=np.zeros(3),
                safe_displacement_gain=1.0,
            )
        ]:
            H, c = barrier.compute_qp_objective(self.conf)
            self.assertFalse(np.allclose(H, 0))
            if np.any(barrier.compute_safe_displacement(self.conf) != 0):
                self.assertFalse(np.allclose(c, 0))

    def test_task_repr(self):
        """Test task string representation."""
        for limit in [
            PositionBarrier(
                "universe", safe_displacement_gain=0.0, p_min=np.zeros(3)
            )
        ]:
            self.assertTrue("gain=" in repr(limit))
            self.assertTrue("safe_displacement=" in repr(limit))
            self.assertTrue("safe_displacement_gain" in repr(limit))
            self.assertTrue("dim" in repr(limit))

    def test_cached(self):
        """Test that cached results are reused."""

        barrier = PositionBarrier(
            "left_hip", p_min=np.zeros(3), p_max=np.zeros(3)
        )
        barrier.compute_qp_objective(self.conf)
        # Check that cache is initially triggered
        self.assertIsNotNone(barrier._Barrier__q_cache)

        # Check that cache is resetted after update
        self.conf.update(self.conf.q + 1.0)
        barrier.compute_qp_inequalities(self.conf)
        self.assertTrue(np.allclose(barrier._Barrier__q_cache, self.conf.q))


class TestBarrierCache(unittest.TestCase):
    """Tests for cache invalidation after configuration updates."""

    def setUp(self):
        """Create a sliding frame without external robot descriptions."""
        model = pin.Model()
        joint_id = model.addJoint(
            0, pin.JointModelPX(), pin.SE3.Identity(), "slider"
        )
        model.addFrame(
            pin.Frame(
                "tool", joint_id, 0, pin.SE3.Identity(), pin.FrameType.OP_FRAME
            )
        )
        self.configuration = Configuration(
            model, model.createData(), np.array([1.0])
        )

    def test_inequalities_refresh_after_small_update(self):
        """A small step across a position bound must update its sign."""
        barrier = PositionBarrier(
            "tool", indices=[0], p_max=np.array([1.000002])
        )
        _, initial_bound = barrier.compute_qp_inequalities(self.configuration)
        self.assertGreater(initial_bound[0], 0.0)

        self.configuration.update(np.array([1.000004]))
        _, updated_bound = barrier.compute_qp_inequalities(self.configuration)

        self.assertLess(updated_bound[0], 0.0)
        np.testing.assert_allclose(
            updated_bound,
            barrier.compute_barrier(self.configuration),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_objective_refreshes_after_small_update(self):
        """A small step must refresh the Jacobian-dependent penalty."""
        barrier = BodySphericalBarrier(
            ("universe", "tool"), d_min=0.5, safe_displacement_gain=1.0
        )
        barrier.compute_qp_objective(self.configuration)

        self.configuration.update(np.array([1.000004]))
        hessian, _ = barrier.compute_qp_objective(self.configuration)

        expected = 1.0 / (4.0 * self.configuration.q[0] ** 2)
        np.testing.assert_allclose(
            hessian, [[expected]], rtol=1e-12, atol=1e-12
        )

    def test_unchanged_configuration_reuses_cache(self):
        """Both QP terms reuse evaluations for an identical configuration."""
        barrier = PositionBarrier("tool", indices=[0], p_max=np.array([2.0]))
        with (
            patch.object(
                barrier, "compute_jacobian", wraps=barrier.compute_jacobian
            ) as jacobian,
            patch.object(
                barrier, "compute_barrier", wraps=barrier.compute_barrier
            ) as value,
        ):
            barrier.compute_qp_objective(self.configuration)
            self.configuration.update(self.configuration.q.copy())
            barrier.compute_qp_inequalities(self.configuration)
            barrier.compute_qp_objective(self.configuration)

        jacobian.assert_called_once()
        value.assert_called_once()
