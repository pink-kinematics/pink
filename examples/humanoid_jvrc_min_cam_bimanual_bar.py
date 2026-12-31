#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["daqp", "loop-rate-limiters", "pin-pink", "pycollada",
# "qpsolvers", "robot_descriptions", "scipy", "trimesh", "viser"]
# ///

"""Compare JVRC-1 MinCAM while both hands move a shared virtual bar."""

import types
from time import perf_counter

import numpy as np
import pinocchio as pin
import qpsolvers
import trimesh
import viser
import viser.uplot
from loop_rate_limiters import RateLimiter
from pinocchio import visualize
from robot_descriptions.loaders.pinocchio import load_robot_description
from scipy.spatial.transform import Rotation

import pink
from pink import solve_ik
from pink.tasks import DampingTask, FrameTask, MinCAMTask, PostureTask
from pink.visualization import start_viser_visualizer

CONTROL_FREQUENCY_HZ = 200.0  # [Hz]
DAMPING_TASK_COST = 3.0  # [cost] [s] / [rad]
POSTURE_TASK_COST = 1e-2  # [cost] / [rad]
MIN_CAM_TASK_COST = 10.0  # [cost] [s] / [kg m^2]
ANKLE_POSITION_TASK_COST = 1000.0  # [cost] / [m]
ANKLE_ORIENTATION_TASK_COST = 2000.0  # [cost] / [rad]
PLOT_DURATION_SECONDS = 8.0  # [s]
MOVE_DURATION_SECONDS = 2.0  # [s]
HOLD_DURATION_SECONDS = 1.0  # [s]
BAR_HOME_OFFSET_METERS = np.array([0.30, 0.0, 0.0])  # [m]
BAR_VERTICAL_OFFSET_METERS = 0.18  # [m]
BAR_RADIUS_METERS = 0.025  # [m]
PREPOSITION_TIME_STEP_SECONDS = 0.01  # [s]
PREPOSITION_MAX_ITERATIONS = 50
PREPOSITION_POSITION_TOLERANCE_METERS = 1e-6  # [m]
PREPOSITION_ORIENTATION_TOLERANCE_RADIANS = 1e-6  # [rad]


def bar_target(home_pose: pin.SE3, time_seconds: float) -> pin.SE3:
    """Move the bar upward, hold, return, and repeat smoothly."""
    cycle_duration = 2.0 * (MOVE_DURATION_SECONDS + HOLD_DURATION_SECONDS)
    cycle_time = time_seconds % cycle_duration
    if cycle_time < MOVE_DURATION_SECONDS:
        phase = cycle_time / MOVE_DURATION_SECONDS
    elif cycle_time < MOVE_DURATION_SECONDS + HOLD_DURATION_SECONDS:
        phase = 1.0
    elif cycle_time < 2.0 * MOVE_DURATION_SECONDS + HOLD_DURATION_SECONDS:
        phase = (
            1.0
            - (cycle_time - MOVE_DURATION_SECONDS - HOLD_DURATION_SECONDS)
            / MOVE_DURATION_SECONDS
        )
    else:
        phase = 0.0

    smooth_phase = phase * phase * (3.0 - 2.0 * phase)
    target = home_pose.copy()
    target.translation[2] += smooth_phase * BAR_VERTICAL_OFFSET_METERS
    return target


def add_comparison_plot(viewer, title, min_cam_data, baseline_data):
    """Create a rolling plot for the two IK solutions."""
    return viewer.gui.add_uplot(
        data=(np.zeros_like(min_cam_data), min_cam_data, baseline_data),
        series=(
            viser.uplot.Series(label="time"),
            viser.uplot.Series(label="MinCAM", stroke="#2ecc71", width=2),
            viser.uplot.Series(label="Baseline", stroke="#e74c3c", width=2),
        ),
        title=title,
        scales={
            "x": viser.uplot.Scale(time=False, auto=True),
            "y": viser.uplot.Scale(auto=True),
        },
        legend=viser.uplot.Legend(show=True),
        aspect=2.5,
    )


def foot_ground_height(robot, configuration: pink.Configuration) -> float:
    """Return the lowest ankle-mesh height in the current configuration."""
    geometry_data = pin.GeometryData(robot.visual_model)
    pin.updateGeometryPlacements(
        robot.model, configuration.data, robot.visual_model, geometry_data
    )
    foot_heights = []
    for index, geometry_object in enumerate(
        robot.visual_model.geometryObjects
    ):
        if "ANKLE" not in geometry_object.name:
            continue
        foot_mesh = trimesh.load_scene(geometry_object.meshPath).to_geometry()
        foot_mesh.apply_scale(geometry_object.meshScale)
        placement = geometry_data.oMg[index]
        world_vertices = foot_mesh.vertices @ placement.rotation.T
        world_vertices += placement.translation
        foot_heights.append(world_vertices[:, 2].min())
    return float(min(foot_heights))


def main() -> None:
    """Run the interactive bimanual JVRC-1 MinCAM comparison."""
    robot = load_robot_description(
        "jvrc_description", root_joint=pin.JointModelFreeFlyer()
    )

    initial_configuration = pink.Configuration(
        robot.model, pin.Data(robot.model), robot.q0.copy()
    )

    wrist_frames = ("l_wrist", "r_wrist")
    initial_wrist_poses = {
        frame: initial_configuration.get_transform_frame_to_world(frame).copy()
        for frame in wrist_frames
    }
    initial_torso_pose = initial_configuration.get_transform_frame_to_world(
        "WAIST_R_S"
    ).copy()
    bar_center = 0.5 * (
        initial_wrist_poses["l_wrist"].translation
        + initial_wrist_poses["r_wrist"].translation
    )
    bar_center += BAR_HOME_OFFSET_METERS
    bar_axis = (
        initial_wrist_poses["l_wrist"].translation
        - initial_wrist_poses["r_wrist"].translation
    )
    bar_axis /= np.linalg.norm(bar_axis)
    # Viser rotates its cylinder geometry so its length follows local Z.
    bar_rotation, _ = Rotation.align_vectors([bar_axis], [[0.0, 0.0, 1.0]])
    bar_home_pose = pin.SE3(bar_rotation.as_matrix(), bar_center)
    contact_wrist_poses = {
        frame: pose.copy() for frame, pose in initial_wrist_poses.items()
    }
    for pose in contact_wrist_poses.values():
        pose.translation += BAR_HOME_OFFSET_METERS
    wrist_poses_in_bar = {
        frame: bar_home_pose.inverse() * pose
        for frame, pose in contact_wrist_poses.items()
    }
    bar_length = np.linalg.norm(
        initial_wrist_poses["l_wrist"].translation
        - initial_wrist_poses["r_wrist"].translation
    )

    solver = (
        "daqp"
        if "daqp" in qpsolvers.available_solvers
        else qpsolvers.available_solvers[0]
    )
    preposition_body_task_specs = (
        ("l_ankle", 10.0, 20.0),
        ("r_ankle", 10.0, 20.0),
        ("PELVIS_S", 2.0, 2.0),
        ("WAIST_R_S", 0.0, 2.0),
        ("NECK_P_S", 0.0, 2.0),
    )
    body_task_specs = (
        ("l_ankle", ANKLE_POSITION_TASK_COST, ANKLE_ORIENTATION_TASK_COST),
        ("r_ankle", ANKLE_POSITION_TASK_COST, ANKLE_ORIENTATION_TASK_COST),
        ("PELVIS_S", 2.0, 2.0),
        ("WAIST_R_S", 0.0, 2.0),
        ("NECK_P_S", 0.0, 2.0),
    )
    configuration_start = pink.Configuration(
        robot.model, pin.Data(robot.model), robot.q0.copy()
    )
    preposition_wrist_tasks = {
        frame: FrameTask(frame, position_cost=1.0, orientation_cost=1.0)
        for frame in wrist_frames
    }
    for frame, task in preposition_wrist_tasks.items():
        task.set_target(contact_wrist_poses[frame])
    preposition_body_tasks = [
        FrameTask(
            frame,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
        )
        for (
            frame,
            position_cost,
            orientation_cost,
        ) in preposition_body_task_specs
    ]
    for task in preposition_body_tasks:
        task.set_target(
            initial_configuration.get_transform_frame_to_world(task.frame)
        )
    preposition_posture = PostureTask(cost=POSTURE_TASK_COST)
    preposition_posture.set_target_from_configuration(configuration_start)
    preposition_tasks = [
        *preposition_body_tasks,
        DampingTask(cost=DAMPING_TASK_COST),
        preposition_posture,
    ]
    for _ in range(PREPOSITION_MAX_ITERATIONS):
        velocity = solve_ik(
            configuration_start,
            preposition_tasks,
            PREPOSITION_TIME_STEP_SECONDS,
            solver=solver,
            constraints=list(preposition_wrist_tasks.values()),
        )
        configuration_start.integrate_inplace(
            velocity, PREPOSITION_TIME_STEP_SECONDS
        )
        wrist_errors = [
            task.compute_error(configuration_start)
            for task in preposition_wrist_tasks.values()
        ]
        positions_converged = all(
            np.linalg.norm(error[:3]) <= PREPOSITION_POSITION_TOLERANCE_METERS
            for error in wrist_errors
        )
        orientations_converged = all(
            np.linalg.norm(error[3:])
            <= PREPOSITION_ORIENTATION_TOLERANCE_RADIANS
            for error in wrist_errors
        )
        if positions_converged and orientations_converged:
            break
    else:
        raise RuntimeError("Could not position the wrists at the bar contacts")

    ground_height = foot_ground_height(robot, configuration_start)

    configuration_min_cam = pink.Configuration(
        robot.model, pin.Data(robot.model), configuration_start.q.copy()
    )
    configuration_baseline = pink.Configuration(
        robot.model, pin.Data(robot.model), configuration_start.q.copy()
    )
    body_tasks_min_cam = [
        FrameTask(
            frame,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
        )
        for frame, position_cost, orientation_cost in body_task_specs
    ]
    body_tasks_baseline = [
        FrameTask(
            frame,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
        )
        for frame, position_cost, orientation_cost in body_task_specs
    ]
    for tasks in (body_tasks_min_cam, body_tasks_baseline):
        for task in tasks:
            target_configuration = (
                configuration_start
                if task.frame in ("l_ankle", "r_ankle")
                else initial_configuration
            )
            task.set_target(
                target_configuration.get_transform_frame_to_world(task.frame)
            )

    wrist_tasks_min_cam = {
        frame: FrameTask(
            frame,
            position_cost=1.0,
            orientation_cost=1.0,
        )
        for frame in wrist_poses_in_bar
    }
    wrist_tasks_baseline = {
        frame: FrameTask(
            frame,
            position_cost=1.0,
            orientation_cost=1.0,
        )
        for frame in wrist_poses_in_bar
    }
    for tasks in (wrist_tasks_min_cam, wrist_tasks_baseline):
        for frame, task in tasks.items():
            task.set_target(contact_wrist_poses[frame])

    wrist_constraints_min_cam = list(wrist_tasks_min_cam.values())
    wrist_constraints_baseline = list(wrist_tasks_baseline.values())

    damping_min_cam = DampingTask(cost=DAMPING_TASK_COST)
    damping_baseline = DampingTask(cost=DAMPING_TASK_COST)
    posture_min_cam = PostureTask(cost=POSTURE_TASK_COST)
    posture_baseline = PostureTask(cost=POSTURE_TASK_COST)
    posture_min_cam.set_target_from_configuration(configuration_min_cam)
    posture_baseline.set_target_from_configuration(configuration_baseline)
    min_cam_task = MinCAMTask(cost=MIN_CAM_TASK_COST)
    tasks_min_cam = [
        *body_tasks_min_cam,
        damping_min_cam,
        posture_min_cam,
        min_cam_task,
    ]
    tasks_baseline = [
        *body_tasks_baseline,
        damping_baseline,
        posture_baseline,
    ]

    target_pose = bar_home_pose
    min_cam_visualizer = start_viser_visualizer(robot)
    viewer = min_cam_visualizer.viewer

    def add_baseline_mesh(self, name, mesh_path, color, scale):
        mesh = trimesh.load_mesh(mesh_path, force="mesh")
        mesh.apply_scale(scale)
        return self.viewer.scene.add_mesh_simple(
            name,
            mesh.vertices,
            mesh.faces,
            color=color[:3],
            opacity=color[3],
        )

    baseline_visualizer = visualize.ViserVisualizer(
        robot.model, robot.collision_model, robot.visual_model
    )
    baseline_visualizer._add_mesh_from_path = types.MethodType(
        add_baseline_mesh, baseline_visualizer
    )
    baseline_visualizer.initViewer(viewer=viewer, open=False)
    baseline_visualizer.loadViewerModel(
        rootNodeName="robot_baseline", visual_color=[0.8, 0.8, 0.8, 0.45]
    )
    baseline_visualizer.displayVisuals(True)
    min_cam_visualizer.display(configuration_min_cam.q)
    baseline_visualizer.display(configuration_baseline.q)

    viewer.scene.add_grid(
        "ground_grid",
        width=2.0,
        height=2.0,
        position=(0.0, 0.0, ground_height),
    )
    bar_orientation = Rotation.from_matrix(bar_home_pose.rotation).as_quat(
        scalar_first=True
    )
    bar_handle = viewer.scene.add_cylinder(
        "/shared_bar_target",
        radius=BAR_RADIUS_METERS,
        height=bar_length,
        color=(235, 165, 55),
        position=target_pose.translation,
        wxyz=bar_orientation,
    )
    wrist_axes = {
        frame: viewer.scene.add_frame(
            f"/{frame}_wrist_target",
            axes_length=0.1,
            axes_radius=0.006,
            origin_radius=0.012,
        )
        for frame in wrist_frames
    }
    wrist_markers = {
        frame: viewer.scene.add_icosphere(
            f"/{frame}_wrist_marker",
            radius=0.018,
            color=(80, 220, 255)
            if frame.startswith("l_")
            else (255, 100, 100),
        )
        for frame in wrist_frames
    }
    for frame, wrist_pose in wrist_poses_in_bar.items():
        wrist_target = target_pose * wrist_pose
        wrist_axes[frame].position = wrist_target.translation
        wrist_axes[frame].wxyz = Rotation.from_matrix(
            wrist_target.rotation
        ).as_quat(scalar_first=True)
        wrist_markers[frame].position = wrist_target.translation

    sample_count = int(PLOT_DURATION_SECONDS * CONTROL_FREQUENCY_HZ)
    time_data = np.linspace(-PLOT_DURATION_SECONDS, 0.0, sample_count)
    plot_data = {
        name: {
            "min_cam": np.zeros(sample_count),
            "baseline": np.zeros(sample_count),
        }
        for name in (
            "momentum",
            "position_error",
            "orientation_error",
            "torso",
        )
    }
    plot_specs = (
        ("momentum", "Centroidal Angular Momentum Norm (kg m²/s)"),
        ("position_error", "Bimanual Wrist Position Error (m)"),
        ("orientation_error", "Bimanual Wrist Orientation Error (rad)"),
        ("torso", "Torso Orientation Deviation (rad)"),
    )
    plots = {
        name: add_comparison_plot(
            viewer,
            title,
            plot_data[name]["min_cam"],
            plot_data[name]["baseline"],
        )
        for name, title in plot_specs
    }
    solve_time_min_cam_data = np.zeros(sample_count)
    solve_time_baseline_data = np.zeros(sample_count)
    solve_time_plot = add_comparison_plot(
        viewer,
        "IK Solve Time Comparison (ms)",
        solve_time_min_cam_data,
        solve_time_baseline_data,
    )
    min_cam_cost_slider = viewer.gui.add_slider(
        "MinCAM Cost",
        min=0.0,
        max=100.0,
        step=1.0,
        initial_value=MIN_CAM_TASK_COST,
    )

    @min_cam_cost_slider.on_update
    def _(event: viser.GuiEvent[viser.GuiSliderHandle]) -> None:
        min_cam_task.set_cost(event.target.value)

    rate = RateLimiter(frequency=CONTROL_FREQUENCY_HZ, warn=False)
    time_step = rate.period
    elapsed_time_seconds = 0.0
    print("Starting JVRC-1 bimanual bar comparison.")
    print("Both robots move the bar up and down in front of the body.")

    while True:
        target_pose = bar_target(bar_home_pose, elapsed_time_seconds)
        bar_handle.position = target_pose.translation
        bar_handle.wxyz = Rotation.from_matrix(target_pose.rotation).as_quat(
            scalar_first=True
        )
        for frame, wrist_pose in wrist_poses_in_bar.items():
            wrist_target = target_pose * wrist_pose
            wrist_tasks_min_cam[frame].set_target(wrist_target)
            wrist_tasks_baseline[frame].set_target(wrist_target)
            wrist_axes[frame].position = wrist_target.translation
            wrist_axes[frame].wxyz = Rotation.from_matrix(
                wrist_target.rotation
            ).as_quat(scalar_first=True)
            wrist_markers[frame].position = wrist_target.translation

        solve_start = perf_counter()
        velocity_min_cam = solve_ik(
            configuration_min_cam,
            tasks_min_cam,
            time_step,
            solver=solver,
            constraints=wrist_constraints_min_cam,
        )
        solve_time_min_cam = (perf_counter() - solve_start) * 1000.0
        solve_start = perf_counter()
        velocity_baseline = solve_ik(
            configuration_baseline,
            tasks_baseline,
            time_step,
            solver=solver,
            constraints=wrist_constraints_baseline,
        )
        solve_time_baseline = (perf_counter() - solve_start) * 1000.0

        metrics = {name: [] for name, _ in plot_specs}
        for configuration, velocity, tasks in (
            (
                configuration_min_cam,
                velocity_min_cam,
                wrist_tasks_min_cam,
            ),
            (
                configuration_baseline,
                velocity_baseline,
                wrist_tasks_baseline,
            ),
        ):
            pin.computeCentroidalMap(
                robot.model, configuration.data, configuration.q
            )
            metrics["momentum"].append(
                np.linalg.norm(configuration.data.Ag[3:6, :] @ velocity)
            )
            position_errors = []
            orientation_errors = []
            for frame, task in tasks.items():
                error = task.compute_error(configuration)
                position_errors.extend(error[:3])
                orientation_errors.extend(error[3:])
            metrics["position_error"].append(np.linalg.norm(position_errors))
            metrics["orientation_error"].append(
                np.linalg.norm(orientation_errors)
            )
            torso_pose = configuration.get_transform_frame_to_world(
                "WAIST_R_S"
            )
            metrics["torso"].append(
                np.linalg.norm(
                    pin.log3(
                        initial_torso_pose.rotation.T @ torso_pose.rotation
                    )
                )
            )

        for name, values in metrics.items():
            plot_data[name]["min_cam"][:-1] = plot_data[name]["min_cam"][1:]
            plot_data[name]["baseline"][:-1] = plot_data[name]["baseline"][1:]
            plot_data[name]["min_cam"][-1], plot_data[name]["baseline"][-1] = (
                values
            )
        solve_time_min_cam_data[:-1] = solve_time_min_cam_data[1:]
        solve_time_baseline_data[:-1] = solve_time_baseline_data[1:]
        solve_time_min_cam_data[-1] = solve_time_min_cam
        solve_time_baseline_data[-1] = solve_time_baseline

        configuration_min_cam.integrate_inplace(velocity_min_cam, time_step)
        configuration_baseline.integrate_inplace(velocity_baseline, time_step)
        min_cam_visualizer.display(configuration_min_cam.q)
        baseline_visualizer.display(configuration_baseline.q)

        time_data[:] = np.linspace(
            elapsed_time_seconds - PLOT_DURATION_SECONDS,
            elapsed_time_seconds,
            sample_count,
        )
        for name in plots:
            plots[name].data = (
                time_data.copy(),
                plot_data[name]["min_cam"].copy(),
                plot_data[name]["baseline"].copy(),
            )
        solve_time_plot.data = (
            time_data.copy(),
            solve_time_min_cam_data.copy(),
            solve_time_baseline_data.copy(),
        )

        rate.sleep()
        elapsed_time_seconds += time_step


if __name__ == "__main__":
    main()
