#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0
#
# /// script
# dependencies = ["daqp", "loop-rate-limiters", "meshcat", "pin-pink",
# "qpsolvers", "robot_descriptions>=1.20"]
# ///

"""RB-Y1 reaching forward, with and without a support polygon limit.

Two RB-Y1 mobile manipulators reach for a target that moves out in front of
them and back. The robot at positive y (on the robots' left) has no stability
limit: it leans as far as it needs to and its center of mass (CoM) leaves the
support polygon, which means a real robot would tip over. The other robot has a
:class:`pink.limits.SupportPolygonLimit`: it reaches as far as it can while
keeping its CoM inside the polygon, and falls short of the target instead.

The support polygon is drawn on the ground under each robot, with the CoM's
projection: green when it is inside the polygon, red when it is outside.
"""

import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin
import qpsolvers
from loop_rate_limiters import RateLimiter
from robot_descriptions.loaders.pinocchio import load_robot_description

import pink
from pink import solve_ik
from pink.limits import SupportPolygonLimit
from pink.tasks import FrameTask, PostureTask
from pink.visualization import start_meshcat_visualizer

# Ground contacts of the RB-Y1 in its "base" frame: the two drive wheels in
# front and the two casters in the back.
CONTACT_POINTS = np.array(
    [
        [0.228, 0.265],  # left wheel
        [0.228, -0.265],  # right wheel
        [-0.276, 0.085],  # left caster
        [-0.276, -0.085],  # right caster
    ]
)

# Margin to keep between the CoM and the edges of the polygon
MARGIN = 0.05  # [m]

# Hand targets move from the initial hand positions to these ones, in front
# of each base, and back
FAR = np.array([1.4, 0.0, 0.4])  # [m]
HAND_OFFSETS = {"ee_left": 0.2, "ee_right": -0.2}  # lateral offsets [m]
PERIOD = 6.0  # [s] to go out and back

# Lateral distance between the two robots
SPACING = 1.6  # [m]


class Robot:
    """One of the two robots of the comparison."""

    def __init__(
        self,
        model: pin.Model,
        name: str,
        y: float,
        with_limit: bool,
        viewer,
    ):
        """Set up tasks, limits and visualization of one robot.

        Args:
            model: Pinocchio model of the RB-Y1, shared by both robots.
            name: Name of the robot in the viewer.
            y: Lateral position of the robot's base.
            with_limit: If set, add the support polygon limit.
            viewer: MeshCat viewer.
        """
        q = pin.neutral(model)
        q[1] = y
        self.configuration = pink.Configuration(model, model.createData(), q)
        # A high cost keeps the base in place, so that only the upper body
        # moves the CoM
        self.base_task = FrameTask(
            "base",
            position_cost=100.0,  # [cost] / [m]
            orientation_cost=100.0,  # [cost] / [rad]
        )
        self.hand_tasks = [
            FrameTask(
                frame,
                position_cost=1.0,  # [cost] / [m]
                orientation_cost=0.0,  # [cost] / [rad]
            )
            for frame in HAND_OFFSETS
        ]
        self.posture_task = PostureTask(cost=1e-2)  # [cost] / [rad]
        self.tasks = [self.base_task, self.posture_task, *self.hand_tasks]
        for task in self.tasks:
            task.set_target_from_configuration(self.configuration)
        self.start = {
            frame: self.configuration.get_transform_frame_to_world(
                frame
            ).translation.copy()
            for frame in HAND_OFFSETS
        }

        # The polygon is given in the base frame, so it moves with the base.
        # A list of limits replaces solve_ik's defaults, so we keep them.
        self.support_limit = SupportPolygonLimit.from_coplanar_contact_points(
            model, "base", CONTACT_POINTS, margin=MARGIN
        )
        self.limits = [model.configuration_limit, model.velocity_limit]
        if with_limit:
            self.limits.append(self.support_limit)

        self.y = y
        self.viewer = viewer[name]
        # Contact points counter-clockwise, slightly above the ground
        corners = CONTACT_POINTS[[0, 2, 3, 1]]
        corners = np.hstack([corners, np.full((len(corners), 1), 1e-3)])
        self.viewer["polygon"].set_object(
            g.TriangularMeshGeometry(corners, [[0, 1, 2], [0, 2, 3]]),
            g.MeshLambertMaterial(
                color=0xFFAA00, opacity=0.6, transparent=True
            ),
        )
        self.viewer["polygon"]["edges"].set_object(
            g.LineLoop(
                g.PointsGeometry(corners.T),
                g.LineBasicMaterial(color=0x000000),
            )
        )
        for frame in HAND_OFFSETS:
            self.viewer[f"{frame}_target"].set_object(
                g.Sphere(0.03), g.MeshLambertMaterial(color=0x0000FF)
            )
        self.com_inside = None

    def update_targets(self, s: float) -> None:
        """Move hand targets a fraction of the way out.

        Args:
            s: Fraction of the way, between 0 and 1.
        """
        for task, (frame, offset) in zip(
            self.hand_tasks, HAND_OFFSETS.items()
        ):
            far = FAR + np.array([0.0, self.y + offset, 0.0])
            position = self.start[frame] + s * (far - self.start[frame])
            task.set_target(pin.SE3(np.eye(3), position))
            self.viewer[f"{frame}_target"].set_transform(
                tf.translation_matrix(position)
            )

    def step(self, solver: str, dt: float) -> None:
        """Solve differential IK and integrate the resulting velocity.

        Args:
            solver: QP solver.
            dt: Integration timestep in [s].
        """
        velocity = solve_ik(
            self.configuration,
            self.tasks,
            dt,
            solver=solver,
            limits=self.limits,
            safety_break=False,
        )
        self.configuration.integrate_inplace(velocity, dt)

    def display_support(self) -> None:
        """Draw the support polygon and the CoM's projection on the ground."""
        base = self.configuration.get_transform_frame_to_world("base")
        self.viewer["polygon"].set_transform(base.np)
        com = pin.centerOfMass(
            self.configuration.model,
            self.configuration.data,
            self.configuration.q,
        )
        distances = self.support_limit.compute_distances(self.configuration)
        com_inside = bool(np.all(distances >= 0.0))
        if com_inside != self.com_inside:
            self.viewer["com"].set_object(
                g.Sphere(0.04),
                g.MeshLambertMaterial(
                    color=0x00CC00 if com_inside else 0xFF0000
                ),
            )
            self.com_inside = com_inside
        self.viewer["com"].set_transform(
            tf.translation_matrix([com[0], com[1], 0.0])
        )


if __name__ == "__main__":
    robot = load_robot_description(
        "rby1_description", root_joint=pin.JointModelPlanar()
    )

    # Initialize visualization: the robot without the limit is loaded by
    # start_meshcat_visualizer, the one with the limit shares its viewer
    viz = start_meshcat_visualizer(robot)
    viz_limited = pin.visualize.MeshcatVisualizer(
        robot.model, robot.collision_model, robot.visual_model
    )
    viz_limited.initViewer(viewer=viz.viewer)
    viz_limited.loadViewerModel(rootNodeName="with_limit")

    unlimited = Robot(
        robot.model, "unlimited", 0.5 * SPACING, False, viz.viewer
    )
    limited = Robot(robot.model, "limited", -0.5 * SPACING, True, viz.viewer)
    print(
        f"Robot at y = {0.5 * SPACING} m: no support polygon limit\n"
        f"Robot at y = {-0.5 * SPACING} m: with a support polygon limit\n"
        "Green sphere on the ground: CoM inside the support polygon\n"
        "Red sphere on the ground: CoM outside, the robot would tip over"
    )

    # Select QP solver
    solver = qpsolvers.available_solvers[0]
    if "daqp" in qpsolvers.available_solvers:
        solver = "daqp"

    rate = RateLimiter(frequency=100.0, warn=False)
    dt = rate.period
    t = 0.0  # [s]
    while True:
        s = 0.5 - 0.5 * np.cos(2.0 * np.pi * t / PERIOD)
        for bot, visualizer in ((unlimited, viz), (limited, viz_limited)):
            bot.update_targets(s)
            bot.step(solver, dt)
            visualizer.display(bot.configuration.q)
            bot.display_support()
        rate.sleep()
        t += dt
