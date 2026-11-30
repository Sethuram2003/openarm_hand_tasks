# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations of the pick-up policy (teacher: touch, IMU and proprioception, plus the exact object pose)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, subtract_frame_transforms

from .. import layout as L
from .sensors import mount_pose_w, read_imu, read_pads

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _base(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"].data
    return robot.root_pos_w.torch - env.scene.env_origins, robot.root_quat_w.torch


def grasp_point_w(env: ManagerBasedEnv, side: str = "right", kind: str = "cube") -> torch.Tensor:
    """Where the grasped object's centre sits in the hand (mount pose composed with the grasp centre), (N, 3)."""
    pos, quat = mount_pose_w(env, side)
    c = torch.tensor(L.GRASP_CENTER_MOUNT[kind], device=env.device).expand_as(pos)
    if side == "left":
        c = c * torch.tensor([1.0, -1.0, 1.0], device=env.device)
    return pos + quat_apply(quat, c)


def pad_forces_hand(env: ManagerBasedEnv, side: str = "right", clip: float = 20.0) -> torch.Tensor:
    """Force on each of the five fingertip pads, in the hand-mount frame [N]. Shape (N, 15)."""
    pads = read_pads(env, side)
    _, quat = mount_pose_w(env, side)
    f = quat_apply_inverse(quat[:, None, :].expand(-1, 5, -1), pads["force"])
    return f.clamp(-clip, clip).reshape(env.num_envs, -1)


def pad_contacts(env: ManagerBasedEnv, side: str = "right", threshold: float = L.PAD_TOUCH_FORCE) -> torch.Tensor:
    """Which fingertip pads touch the object (1/0). Shape (N, 5)."""
    return (read_pads(env, side)["normal_force"].norm(dim=-1) > threshold).float()


def wrist_imu(env: ManagerBasedEnv, side: str = "right") -> torch.Tensor:
    """Wrist IMU: acceleration in g (gravity reaction included) and angular velocity [rad/s]. Shape (N, 6)."""
    acc, gyro = read_imu(env, side)
    return torch.cat([acc / 9.81, gyro], dim=-1)


def object_pose_b(env: ManagerBasedEnv) -> torch.Tensor:
    """Object position and orientation (x, y, z, w) in the robot base frame (privileged). Shape (N, 7)."""
    obj = env.scene["object"].data
    base_pos, base_quat = _base(env)
    pos, quat = subtract_frame_transforms(base_pos, base_quat, obj.root_pos_w.torch - env.scene.env_origins,
                                          obj.root_quat_w.torch)  # fmt: skip
    return torch.cat([pos, quat], dim=-1)


def object_lin_vel_b(env: ManagerBasedEnv) -> torch.Tensor:
    """Object linear velocity in the robot base frame (privileged). Shape (N, 3)."""
    _, base_quat = _base(env)
    return quat_apply_inverse(base_quat, env.scene["object"].data.root_lin_vel_w.torch)


def grasp_point_to_object_b(env: ManagerBasedEnv, side: str = "right") -> torch.Tensor:
    """From the hand's grasp point to the object centre, robot base frame (privileged). Shape (N, 3)."""
    _, base_quat = _base(env)
    d = env.scene["object"].data.root_pos_w.torch - env.scene.env_origins - grasp_point_w(env, side)
    return quat_apply_inverse(base_quat, d)


def policy_last_action(env: ManagerBasedEnv, terms: tuple[str, ...] = ("right_arm", "right_hand")) -> torch.Tensor:
    """Last action of the policy's own terms only (so environments with more action terms see the same vector)."""
    return torch.cat([env.action_manager.get_term(t).raw_actions for t in terms], dim=-1)
