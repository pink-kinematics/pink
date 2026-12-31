#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: Apache-2.0

"""Kinematic tasks."""

from .com_task import ComTask
from .damping_task import DampingTask
from .frame_task import FrameTask
from .joint_coupling_task import JointCouplingTask
from .joint_velocity_task import JointVelocityTask
from .linear_holonomic_task import LinearHolonomicTask
from .low_acceleration_task import LowAccelerationTask
from .manipulability_task import ManipulabilityTask
from .min_cam_task import MinCAMTask
from .omniwheel_task import OmniwheelTask
from .posture_task import PostureTask
from .relative_frame_task import RelativeFrameTask
from .rolling_task import RollingTask
from .task import Task

__all__ = [
    "ComTask",
    "DampingTask",
    "FrameTask",
    "JointCouplingTask",
    "JointVelocityTask",
    "LinearHolonomicTask",
    "LowAccelerationTask",
    "ManipulabilityTask",
    "MinCAMTask",
    "OmniwheelTask",
    "PostureTask",
    "RelativeFrameTask",
    "RollingTask",
    "Task",
]
