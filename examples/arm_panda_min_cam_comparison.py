#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["daqp", "loop-rate-limiters", "pin-pink", "pycollada",
# "qpsolvers", "robot_descriptions", "scipy", "trimesh", "viser"]
# ///

"""Compare Panda IK with and without centroidal angular momentum minimization.

Both robots track the same moving end-effector target with a soft frame task.
The gray robot is the baseline. The colored robot also has a MinCAMTask, which
favors joint velocities that produce less centroidal angular momentum.
"""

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
from scipy.spatial.transform import Rotation, Slerp

import pink
from pink import solve_ik
from pink.tasks import DampingTask, FrameTask, MinCAMTask, PostureTask
from pink.utils import custom_configuration_vector
from pink.visualization import start_viser_visualizer

CONTROL_FREQUENCY_HZ = 200.0
DAMPING_TASK_COST = 1e-3  # [cost] / [rad/s]
POSTURE_TASK_COST = 1e-3  # [cost] / [rad]
MIN_CAM_TASK_COST = 10.0  # [cost] [s] / [kg m^2]
PLOT_DURATION_SECONDS = 5.0
TARGET_TRANSLATION_AMPLITUDE_METERS = np.array([0.12, 0.09, 0.06])
TARGET_ROTATION_AMPLITUDE_RAD = np.array([0.27, 0.23, 0.30])
TARGET_TRANSITION_SECONDS = 2.5
TARGET_HOLD_SECONDS = 1.5


def interpolate_poses(pose_start: pin.SE3, pose_end: pin.SE3, fraction: float):
    """Interpolate smoothly between two end-effector poses."""
    smooth_fraction = fraction**2 * (3.0 - 2.0 * fraction)
    translation = (
        1.0 - smooth_fraction
    ) * pose_start.translation + smooth_fraction * pose_end.translation
    rotation_interpolation = Slerp(
        [0.0, 1.0],
        Rotation.concatenate(
            [
                Rotation.from_matrix(pose_start.rotation),
                Rotation.from_matrix(pose_end.rotation),
            ]
        ),
    )
    rotation = rotation_interpolation(smooth_fraction).as_matrix()
    return pin.SE3(rotation, translation)


def end_effector_target(
    home_end_effector_pose: pin.SE3, time_seconds: float
) -> pin.SE3:
    """Move between the home pose and an offset pose with pauses."""
    translation = TARGET_TRANSLATION_AMPLITUDE_METERS
    rotation = TARGET_ROTATION_AMPLITUDE_RAD
    offset_pose = home_end_effector_pose * pin.exp6(
        pin.Motion(np.concatenate((translation, rotation)))
    )
    target_poses = (home_end_effector_pose, offset_pose)
    segment_duration = TARGET_TRANSITION_SECONDS + TARGET_HOLD_SECONDS
    segment_index = int(time_seconds // segment_duration) % len(target_poses)
    segment_time = time_seconds % segment_duration
    pose_start = target_poses[segment_index]
    pose_end = target_poses[(segment_index + 1) % len(target_poses)]

    if segment_time >= TARGET_TRANSITION_SECONDS:
        return pose_end.copy()

    interpolation_fraction = segment_time / TARGET_TRANSITION_SECONDS
    return interpolate_poses(pose_start, pose_end, interpolation_fraction)


def main() -> None:
    """Run the interactive Panda MinCAM comparison."""
    robot = load_robot_description("panda_description", root_joint=None)
    end_effector_frame_name = "panda_hand_tcp"

    # The overlay visualizer loads the colored baseline robot first.
    min_cam_visualizer = start_viser_visualizer(robot)
    viewer = min_cam_visualizer.viewer

    baseline_color = [0.8, 0.8, 0.8, 0.5]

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
        robot.model,
        robot.collision_model,
        robot.visual_model,
    )
    baseline_visualizer._add_mesh_from_path = types.MethodType(
        add_baseline_mesh, baseline_visualizer
    )
    baseline_visualizer.initViewer(viewer=viewer, open=False)
    baseline_visualizer.loadViewerModel(
        rootNodeName="robot_baseline", visual_color=baseline_color
    )
    baseline_visualizer.displayVisuals(True)

    initial_configuration = custom_configuration_vector(
        robot,
        panda_joint1=0.0,
        panda_joint2=-0.785398,
        panda_joint3=0.0,
        panda_joint4=-2.35619,
        panda_joint5=0.0,
        panda_joint6=1.5708,
        panda_joint7=0.785398,
        panda_finger_joint1=0.02,
        panda_finger_joint2=0.02,
    )
    configuration_min_cam = pink.Configuration(
        robot.model, pin.Data(robot.model), initial_configuration.copy()
    )
    configuration_baseline = pink.Configuration(
        robot.model, pin.Data(robot.model), initial_configuration.copy()
    )
    frame_task_min_cam = FrameTask(
        end_effector_frame_name, position_cost=1.0, orientation_cost=1.0
    )
    frame_task_baseline = FrameTask(
        end_effector_frame_name, position_cost=1.0, orientation_cost=1.0
    )
    damping_min_cam = DampingTask(cost=DAMPING_TASK_COST)
    damping_baseline = DampingTask(cost=DAMPING_TASK_COST)
    posture_min_cam = PostureTask(cost=POSTURE_TASK_COST)
    posture_baseline = PostureTask(cost=POSTURE_TASK_COST)
    min_cam_task = MinCAMTask(cost=MIN_CAM_TASK_COST)
    posture_min_cam.set_target_from_configuration(configuration_min_cam)
    posture_baseline.set_target_from_configuration(configuration_baseline)

    home_end_effector_pose = (
        configuration_min_cam.get_transform_frame_to_world(
            end_effector_frame_name
        ).copy()
    )
    frame_task_min_cam.set_target(home_end_effector_pose)
    frame_task_baseline.set_target(home_end_effector_pose)
    min_cam_visualizer.display(configuration_min_cam.q)
    baseline_visualizer.display(configuration_baseline.q)

    solver = (
        "daqp"
        if "daqp" in qpsolvers.available_solvers
        else qpsolvers.available_solvers[0]
    )
    viewer.scene.add_grid("ground_grid", width=2.0, height=2.0)

    target_pose = home_end_effector_pose.copy()
    target_handle = viewer.scene.add_transform_controls(
        "/end_effector_target",
        position=target_pose.translation,
        wxyz=Rotation.from_matrix(target_pose.rotation).as_quat(
            scalar_first=True
        ),
        scale=0.2,
        line_width=2.0,
    )
    end_effector_axes = viewer.scene.add_frame(
        "/end_effector_axes", axes_length=0.14, axes_radius=0.008
    )
    auto_drive = viewer.gui.add_checkbox(
        "Auto-drive target", initial_value=True
    )
    auto_driving = {"value": True}

    @auto_drive.on_update
    def _(event: viser.GuiEvent[viser.GuiCheckboxHandle]) -> None:
        auto_driving["value"] = event.target.value

    @target_handle.on_update
    def _(event: viser.TransformControlsEvent) -> None:
        if auto_driving["value"]:
            return
        target_pose.translation = np.asarray(event.target.position)
        target_pose.rotation = Rotation.from_quat(
            event.target.wxyz, scalar_first=True
        ).as_matrix()

    plot_sample_count = int(PLOT_DURATION_SECONDS * CONTROL_FREQUENCY_HZ)
    plot_time_data = np.linspace(
        -PLOT_DURATION_SECONDS, 0.0, plot_sample_count
    )
    momentum_min_cam_data = np.zeros(plot_sample_count)
    momentum_baseline_data = np.zeros(plot_sample_count)
    tracking_error_min_cam_data = np.zeros(plot_sample_count)
    tracking_error_baseline_data = np.zeros(plot_sample_count)
    solve_time_min_cam_data = np.zeros(plot_sample_count)
    solve_time_baseline_data = np.zeros(plot_sample_count)

    def add_comparison_plot(title, min_cam_data, baseline_data):
        return viewer.gui.add_uplot(
            data=(plot_time_data, min_cam_data, baseline_data),
            series=(
                viser.uplot.Series(label="time"),
                viser.uplot.Series(label="MinCAM", stroke="#2ecc71", width=2),
                viser.uplot.Series(
                    label="Baseline",
                    stroke="#e74c3c",
                    width=2,
                    dash=(4.0, 4.0),
                ),
            ),
            title=title,
            scales={
                "x": viser.uplot.Scale(time=False, auto=True),
                "y": viser.uplot.Scale(auto=True),
            },
            legend=viser.uplot.Legend(show=True),
            aspect=2.5,
        )

    momentum_plot = add_comparison_plot(
        "Centroidal Angular Momentum Norm (kg m²/s)",
        momentum_min_cam_data,
        momentum_baseline_data,
    )
    tracking_error_plot = add_comparison_plot(
        "Cost-Scaled Frame Task Error Norm",
        tracking_error_min_cam_data,
        tracking_error_baseline_data,
    )
    solve_time_plot = add_comparison_plot(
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

    print("Starting Panda MinCAM comparison.")
    print("The target moves smoothly, pauses, and returns to its start pose.")
    print("Disable Auto-drive target to drag the target frame manually.")
    print(
        "Adjust MinCAM Cost to compare momentum reduction and tracking error."
    )

    rate = RateLimiter(frequency=CONTROL_FREQUENCY_HZ, warn=False)
    time_step = rate.period
    elapsed_time_seconds = 0.0
    while True:
        if auto_driving["value"]:
            target_pose = end_effector_target(
                home_end_effector_pose, elapsed_time_seconds
            )
            target_handle.position = target_pose.translation
            target_handle.wxyz = Rotation.from_matrix(
                target_pose.rotation
            ).as_quat(scalar_first=True)
        frame_task_min_cam.set_target(target_pose)
        frame_task_baseline.set_target(target_pose)

        solve_start = perf_counter()
        velocity_min_cam = solve_ik(
            configuration_min_cam,
            [
                frame_task_min_cam,
                damping_min_cam,
                posture_min_cam,
                min_cam_task,
            ],
            time_step,
            solver=solver,
        )
        solve_time_min_cam = (perf_counter() - solve_start) * 1000.0
        solve_start = perf_counter()
        velocity_baseline = solve_ik(
            configuration_baseline,
            [frame_task_baseline, damping_baseline, posture_baseline],
            time_step,
            solver=solver,
        )
        solve_time_baseline = (perf_counter() - solve_start) * 1000.0

        pin.computeCentroidalMap(
            robot.model, configuration_min_cam.data, configuration_min_cam.q
        )
        angular_momentum_matrix_min_cam = configuration_min_cam.data.Ag[
            3:6, :
        ].copy()
        angular_momentum_norm_min_cam = np.linalg.norm(
            angular_momentum_matrix_min_cam @ velocity_min_cam
        )

        pin.computeCentroidalMap(
            robot.model, configuration_baseline.data, configuration_baseline.q
        )
        angular_momentum_matrix_baseline = configuration_baseline.data.Ag[
            3:6, :
        ].copy()
        angular_momentum_norm_baseline = np.linalg.norm(
            angular_momentum_matrix_baseline @ velocity_baseline
        )

        configuration_min_cam.integrate_inplace(velocity_min_cam, time_step)
        configuration_baseline.integrate_inplace(velocity_baseline, time_step)

        frame_error_min_cam = frame_task_min_cam.compute_error(
            configuration_min_cam
        )
        frame_error_baseline = frame_task_baseline.compute_error(
            configuration_baseline
        )
        tracking_error_min_cam = np.linalg.norm(
            frame_task_min_cam.cost * frame_error_min_cam
        )
        tracking_error_baseline = np.linalg.norm(
            frame_task_baseline.cost * frame_error_baseline
        )
        min_cam_visualizer.display(configuration_min_cam.q)
        baseline_visualizer.display(configuration_baseline.q)
        end_effector_pose = configuration_min_cam.get_transform_frame_to_world(
            end_effector_frame_name
        )
        end_effector_axes.position = end_effector_pose.translation
        end_effector_axes.wxyz = Rotation.from_matrix(
            end_effector_pose.rotation
        ).as_quat(scalar_first=True)

        plot_time_data = np.roll(plot_time_data, -1)
        plot_time_data[-1] = elapsed_time_seconds
        momentum_min_cam_data = np.roll(momentum_min_cam_data, -1)
        momentum_min_cam_data[-1] = angular_momentum_norm_min_cam
        momentum_baseline_data = np.roll(momentum_baseline_data, -1)
        momentum_baseline_data[-1] = angular_momentum_norm_baseline
        momentum_plot.data = (
            plot_time_data,
            momentum_min_cam_data,
            momentum_baseline_data,
        )

        tracking_error_min_cam_data = np.roll(tracking_error_min_cam_data, -1)
        tracking_error_min_cam_data[-1] = tracking_error_min_cam
        tracking_error_baseline_data = np.roll(
            tracking_error_baseline_data, -1
        )
        tracking_error_baseline_data[-1] = tracking_error_baseline
        tracking_error_plot.data = (
            plot_time_data,
            tracking_error_min_cam_data,
            tracking_error_baseline_data,
        )

        solve_time_min_cam_data = np.roll(solve_time_min_cam_data, -1)
        solve_time_min_cam_data[-1] = solve_time_min_cam
        solve_time_baseline_data = np.roll(solve_time_baseline_data, -1)
        solve_time_baseline_data[-1] = solve_time_baseline
        solve_time_plot.data = (
            plot_time_data,
            solve_time_min_cam_data,
            solve_time_baseline_data,
        )

        rate.sleep()
        elapsed_time_seconds += time_step


if __name__ == "__main__":
    main()
