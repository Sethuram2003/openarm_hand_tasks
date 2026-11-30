# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations of the tactile mapping task: only what the robot itself can sense (touch and proprioception)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse

from .tactile import index_fingertips, read_fingertips

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def fingertip_forces(env: ManagerBasedEnv) -> torch.Tensor:
    """Normal contact force on every tactile sensor [N]. Shape (N, 22)."""
    return read_fingertips(env).net_forces


def fingertip_contacts_b(env: ManagerBasedEnv) -> torch.Tensor:
    """Contact location of every tactile sensor in the robot base frame (zeros without contact). Shape (N, 66)."""
    frame = read_fingertips(env)
    robot = env.scene["robot"].data
    base_pos = (robot.root_pos_w.torch - env.scene.env_origins)[:, None, :]
    base_quat = robot.root_quat_w.torch[:, None, :].expand(-1, frame.points.shape[1], -1)
    points_b = quat_apply_inverse(base_quat, frame.points - base_pos)
    return torch.where(frame.contact[..., None], points_b, 0.0).reshape(env.num_envs, -1)


def index_fingertips_b(env: ManagerBasedEnv) -> torch.Tensor:
    """Right and left index probing points and finger directions in the robot base frame. Shape (N, 12)."""
    pos, axis = index_fingertips(env)
    robot = env.scene["robot"].data
    base_pos = (robot.root_pos_w.torch - env.scene.env_origins)[:, None, :]
    base_quat = robot.root_quat_w.torch[:, None, :].expand(-1, 2, -1)
    return torch.cat([quat_apply_inverse(base_quat, pos - base_pos), quat_apply_inverse(base_quat, axis)],
                     dim=-1).reshape(env.num_envs, -1)  # fmt: skip
