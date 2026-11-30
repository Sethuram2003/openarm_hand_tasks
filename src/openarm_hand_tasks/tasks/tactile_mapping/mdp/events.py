# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset event of the tactile mapping task: place the cube and the ball at random in their regions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_objects(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    cube_cfg: SceneEntityCfg | None = None,
    ball_cfg: SceneEntityCfg | None = None,
    jitter: float = L.PLACEMENT_JITTER,
    cube_yaw_range: tuple[float, float] = L.CUBE_YAW_RANGE,
    drop_height: float = 0.0,
    write_velocity: bool = False,
):
    """Put the cube in the right hand's region and the ball in the left hand's, each within ``jitter`` of the
    region centre, resting on the table (``drop_height`` above it), the cube turned at random about z.

    ``write_velocity`` also zeroes the objects' velocities; leave it off for kinematic (fixed) objects.
    """
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    num = len(env_ids)
    if num == 0:
        return
    cube_cfg = cube_cfg or SceneEntityCfg("cube")
    ball_cfg = ball_cfg or SceneEntityCfg("ball")
    dev = env.device
    origins = env.scene.env_origins[env_ids]
    for cfg, (cx, cy), z, yaw_range in (
        (cube_cfg, L.CUBE_REGION, L.TABLE_TOP_Z + L.CUBE_SIZE / 2, cube_yaw_range),
        (ball_cfg, L.BALL_REGION, L.TABLE_TOP_Z + L.BALL_RADIUS, (0.0, 0.0)),
    ):
        asset = env.scene[cfg.name]
        pos = torch.empty(num, 3, device=dev)
        pos[:, 0] = cx + (torch.rand(num, device=dev) * 2 - 1) * jitter
        pos[:, 1] = cy + (torch.rand(num, device=dev) * 2 - 1) * jitter
        pos[:, 2] = z + drop_height
        yaw = yaw_range[0] + torch.rand(num, device=dev) * (yaw_range[1] - yaw_range[0])
        zeros = torch.zeros(num, device=dev)
        quat = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)  # (x, y, z, w)
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos + origins, quat], dim=-1), env_ids=env_ids)
        if write_velocity:
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=dev), env_ids=env_ids)
