#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0
#
# /// script
# dependencies = ["daqp", "loop-rate-limiters", "meshcat", "pin-pink",
# "qpsolvers", "robot_descriptions", "xacrodoc"]
# ///

"""Universal Robots UR5 arm avoiding obstacles that are fixed in the world.

Obstacles are attached to the "universe" joint of the collision model. They
don't add any degree of freedom to the inverse kinematics problem.
"""

try:
    import coal
except ImportError:  # Pinocchio < 3.5
    import hppfcl as coal

import meshcat_shapes
import numpy as np
import pinocchio as pin
import qpsolvers
from loop_rate_limiters import RateLimiter
from robot_descriptions.loaders.pinocchio import load_robot_description

import pink
from pink import solve_ik
from pink.barriers import SelfCollisionBarrier
from pink.tasks import FrameTask, PostureTask
from pink.visualization import start_meshcat_visualizer

UNIVERSE_JOINT = 0

# Spheres that approximate the end of the arm: frame name -> radius in [m]
ROBOT_SPHERES = {
    "wrist_1_link": 0.07,
    "wrist_2_link": 0.07,
    "tool0": 0.05,
}

# Spherical obstacles: (position in the world frame, radius), all in [m]
OBSTACLES = [
    (np.array([0.0, 0.5, 0.28]), 0.08),
    (np.array([-0.2, 0.7, 0.35]), 0.08),
]


def add_robot_spheres(model, collision_model):
    """Attach spheres to the arm and return their geometry indices."""
    indices = []
    for name, radius in ROBOT_SPHERES.items():
        frame = model.frames[model.getFrameId(name)]
        sphere = pin.GeometryObject(
            f"{name}_sphere",
            frame.parentJoint,
            frame.placement,
            coal.Sphere(radius),
        )
        indices.append(collision_model.addGeometryObject(sphere))
    return indices


def add_obstacles(collision_model, visual_model):
    """Fix obstacles to the world and return their geometry indices."""
    indices = []
    for i, (position, radius) in enumerate(OBSTACLES):
        obstacle = pin.GeometryObject(
            f"obstacle_{i}",
            UNIVERSE_JOINT,
            pin.SE3(np.eye(3), position),
            coal.Sphere(radius),
        )
        obstacle.meshColor = np.array([0.8, 0.2, 0.2, 1.0])
        indices.append(collision_model.addGeometryObject(obstacle))
        visual_model.addGeometryObject(obstacle)
    return indices


if __name__ == "__main__":
    robot = load_robot_description("ur5_official_description", root_joint=None)

    # Only check the arm spheres against the obstacles
    collision_model = robot.collision_model
    collision_model.removeAllCollisionPairs()
    robot_ids = add_robot_spheres(robot.model, collision_model)
    obstacle_ids = add_obstacles(collision_model, robot.visual_model)
    for robot_id in robot_ids:
        for obstacle_id in obstacle_ids:
            collision_model.addCollisionPair(
                pin.CollisionPair(robot_id, obstacle_id)
            )

    # Visual data was created before we added obstacles
    robot.visual_data = robot.visual_model.createData()
    viz = start_meshcat_visualizer(robot)

    end_effector_task = FrameTask(
        "tool0",
        position_cost=10.0,  # [cost] / [m]
        orientation_cost=1.0,  # [cost] / [rad]
    )
    posture_task = PostureTask(
        cost=1e-3,  # [cost] / [rad]
    )
    tasks = [end_effector_task, posture_task]

    collision_barrier = SelfCollisionBarrier(
        n_collision_pairs=len(collision_model.collisionPairs),
        gain=20.0,
        safe_displacement_gain=1.0,
        d_min=0.02,  # [m]
    )
    barriers = [collision_barrier]

    # Start with the gripper pointing down, clear of all obstacles
    q_ref = np.array([0.78, -1.29, 1.45, -1.74, -1.57, -0.79])
    configuration = pink.Configuration(
        robot.model,
        robot.data,
        q_ref,
        collision_model=collision_model,
        collision_data=collision_model.createData(),
    )
    for task in tasks:
        task.set_target_from_configuration(configuration)
    viz.display(configuration.q)

    viewer = viz.viewer
    meshcat_shapes.frame(viewer["end_effector_target"], opacity=0.5)
    meshcat_shapes.frame(viewer["end_effector"], opacity=1.0)

    # Select QP solver
    solver = qpsolvers.available_solvers[0]
    if "daqp" in qpsolvers.available_solvers:
        solver = "daqp"

    rate = RateLimiter(frequency=200.0)
    dt = rate.period
    t = 0.0  # [s]
    while True:
        # Sweep the target from side to side, through the first obstacle
        end_effector_target = end_effector_task.transform_target_to_world
        end_effector_target.translation[0] = 0.35 * np.cos(t / 2)
        end_effector_target.translation[1] = 0.5
        end_effector_target.translation[2] = 0.35

        # Update visualization frames
        viewer["end_effector_target"].set_transform(end_effector_target.np)
        viewer["end_effector"].set_transform(
            configuration.get_transform_frame_to_world(
                end_effector_task.frame
            ).np
        )

        velocity = solve_ik(
            configuration,
            tasks,
            dt,
            solver=solver,
            barriers=barriers,
        )
        configuration.integrate_inplace(velocity, dt)

        # Visualize result at fixed FPS
        viz.display(configuration.q)
        rate.sleep()
        t += dt
