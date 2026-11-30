# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset of the in-hand tasks: robot posture and object, either on the table (pick-up) or already in the right hand."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _posture(start_in_hand: bool, kind: str) -> dict[str, float]:
    if start_in_hand:
        q = {**L.arm_joint_pos("right", L.RIGHT_PRESENT_ARM), **L.hand_joint_pos("right", L.GRASP_POSTURE[kind])}
        q.update({**L.arm_joint_pos("left", L.LEFT_HOME_ARM), **L.hand_joint_pos("left", L.FEEL_OPEN_POSTURE)})
    else:
        q = {**L.arm_joint_pos("right", L.RIGHT_PREGRASP_ARM), **L.hand_joint_pos("right", L.OPEN_POSTURE)}
        q.update({**L.arm_joint_pos("left", L.LEFT_PARK_ARM), **L.hand_joint_pos("left", L.FEEL_OPEN_POSTURE)})
    return q


def reset_robot_and_object(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    joint_noise: float = 0.0,
    object_jitter: float = L.OBJECT_TABLE_JITTER,
    drop_height: float = 0.012,
):
    """Put the robot into its start posture (joint state and joint targets of every joint, so the joints without an
    action term hold it) and the object on the table in front of the right hand at a random spot and turn, or, when
    ``env.cfg.start_in_hand`` is set, the right hand already holding it at the presentation pose."""
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    num = len(env_ids)
    if num == 0:
        return
    in_hand = bool(getattr(env.cfg, "start_in_hand", False))
    kind = getattr(env.cfg, "object_kind", "cube")
    kind = kind if kind in L.GRASP_POSTURE else "cube"
    robot = env.scene["robot"]
    dev = env.device
    q = robot.data.default_joint_pos.torch[env_ids].clone()
    names = robot.joint_names
    for name, value in _posture(in_hand, kind).items():
        q[:, names.index(name)] = value
    if joint_noise > 0 and not in_hand:
        q += (torch.rand_like(q) * 2 - 1) * joint_noise
        lim = robot.data.soft_joint_pos_limits.torch[env_ids]
        q = torch.clamp(q, lim[..., 0], lim[..., 1])
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    robot.actuators.target_command.set_position_index(value=q, env_ids=env_ids)

    obj = env.scene["object"]
    origins = env.scene.env_origins[env_ids]
    if in_hand:
        pos, quat = L.IN_HAND_POSE[kind]
        pos = torch.tensor(pos, device=dev).expand(num, 3)
        quat = torch.tensor(quat, device=dev).expand(num, 4)
    else:
        pos = torch.empty(num, 3, device=dev)
        pos[:, 0] = L.OBJECT_TABLE_XY[0] + (torch.rand(num, device=dev) * 2 - 1) * object_jitter
        pos[:, 1] = L.OBJECT_TABLE_XY[1] + (torch.rand(num, device=dev) * 2 - 1) * object_jitter
        pos[:, 2] = L.TABLE_TOP_Z + max(L.CUBE_SIZE / 2, L.BALL_RADIUS) + drop_height
        yaw = (torch.rand(num, device=dev) * 2 - 1) * math.pi
        zeros = torch.zeros(num, device=dev)
        quat = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
    obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos + origins, quat], dim=-1), env_ids=env_ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=dev), env_ids=env_ids)
