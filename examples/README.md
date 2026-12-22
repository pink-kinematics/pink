# Examples

The following examples include *tasks* and *limits*:

- [Arm: UR5](#arm-ur5)
- [Arm: Panda](#arm-panda)
- [Flying dual-arm UR3](#flying-dual-arm-ur3)
- [Humanoid: Draco 3](#humanoid-draco-3)
- [Inverse kinematics of a UR10 arm](#inverse-kinematics-of-a-ur10-arm)
- [Manipulability](#manipulability)
- [Centroidal angular momentum](#centroidal-angular-momentum)
- [Mobile: Stretch](#mobile-stretch)
- [Wheeled biped: Upkie](#wheeled-biped-upkie)

Check out the [barriers](barriers/) sub-directory for more examples including *control barrier functions*.

## Arm: UR5

A UR5 arm tracking a moving target:

https://github.com/stephane-caron/pink/assets/1189580/d0d6aae9-326b-45fe-8cd3-013f29f7343a

| Task         | Cost      |
|--------------|-----------|
| End-effector | 1         |
| Posture      | $10^{-3}$ |

## Arm: Panda

A Panda arm tracking an interactive target in Viser:

https://github.com/user-attachments/assets/1c4ac222-8e3f-469d-95c3-550f1c0979fa

## Flying dual-arm UR3

A pair of UR3 arms on a mobile body tracking moving targets:

https://github.com/stephane-caron/pink/assets/1189580/ef3f2571-6188-4b14-ae3f-b22428b11f5c

| Task | Cost |
|------|------|
| Mobile base | 1 |
| Left end-effector | 1 |
| Right end-effector | 1 |
| Posture | $10^{-3}$ |

## Humanoid: Draco 3

A Draco 3 humanoid moving its right hand laterally while standing. This model includes a closed kinematic chain, implemented in the example with a ``JointCouplingTask``:

https://github.com/stephane-caron/pink/assets/1189580/db6acda8-82a4-4f4d-9acf-1fc3d831e222

| Task | Cost |
|------|------|
| Left foot | (1, 1) |
| Left knee coupling | 100 |
| Posture | $10^{-1}$ |
| Right foot | (1, 1) |
| Right knee coupling | 100 |
| Right wrist | (4, 4) |
| Torso | (1, 0) |

## Inverse kinematics of a UR10 arm

A UR10 arm solving inverse kinematics (by iterating differential IK) to find a configuration that achieves a given end-effector pose:

```console
$ uv run inverse_kinematics_ur10.py
Starting from error_norm = 2.4
Desired precision is error_norm < 1e-08
Terminated after 141 steps with error_norm = 1.1e-09
```

| Task         | Cost |
|--------------|------|
| End-effector | 1    |

## Manipulability

Two examples demonstrate the `ManipulabilityTask`:

- **Planar 2-DOF**: A simple planar robot arm moving in the XY-plane, with interactive Viser sliders to tune manipulability rate and damping in real-time.
- **Panda comparison**: Side-by-side comparison of two Panda arms tracking the same end-effector target: one with `ManipulabilityTask` optimization (full opacity) and one without (gray, 50% opacity).

## Centroidal angular momentum

Run `PYTHONPATH="$PWD" uv run --script examples/arm_panda_min_cam_comparison.py` from the repository root to compare two Panda IK solutions tracking the same end-effector target. The target moves smoothly from the starting pose to an offset pose, pauses, and returns. Both robots use the same soft frame task, damping task, and posture task. The colored robot adds `MinCAMTask`. The plots show centroidal angular momentum norm, the `FrameTask` cost-scaled pose-error norm, and IK solve time. A MinCAM Cost slider controls the trade-off, and coordinate axes mark the end effector. The earlier continuously moving target version is available with `PYTHONPATH="$PWD" uv run --script examples/arm_panda_min_cam_comparison_continuous.py`.

Run `PYTHONPATH="$PWD" uv run --script examples/humanoid_jvrc_min_cam_bimanual_bar.py` to compare two JVRC-1 humanoids moving a shared virtual bar up and down in front of the body. Hard constraints keep both wrist frames at matching bar-relative poses. Soft tasks track both initial foot poses, the pelvis pose, and the torso and neck orientations. The colored robot also uses `MinCAMTask`. The plots show the norm of centroidal angular momentum, combined bimanual wrist position and orientation errors, torso orientation deviation, and IK solve time. This is a kinematic comparison and does not simulate support forces or demonstrate balance stability.

## Mobile: Stretch

Move a Stretch RE1 with a fixed fingertip target around the origin:

https://github.com/stephane-caron/pink/assets/1189580/711c4b92-6234-41bd-945b-e6c043f6b2e6

| Task | Position cost | Orientation cost |
|------|---------------|------------------|
| Mobile base | $0.1$ | 1 |
| Fingertip | 1 | $10^{-4}$ |

## Wheeled biped: Upkie

An Upkie wheeled biped rolling without slipping:

https://github.com/user-attachments/assets/18ae0b68-21a2-44ec-af48-1d8ab4a7e658

| Task | Position cost | Orientation cost |
|------|---------------|------------------|
| Floating base | $1$ | $1$ |
| Left wheel rolling | $10$ | - |
| Right wheel rolling | $10$ | - |
| Left wheel position | $1$ | $0$ |
| Right wheel position | $1$ | $0$ |
