# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged observations of the arrangement teacher (exact simulator state, in the robot base frame)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import subtract_frame_transforms

from .state import centre_of, fingertips, get_state, palm_centres, target_frames, yaw_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _in_base(env: ManagerBasedRLEnv, points: torch.Tensor) -> torch.Tensor:
    """Environment-frame points (N, ..., 3) expressed in the robot base frame."""
    robot = env.scene["robot"].data
    base_pos = robot.root_pos_w.torch - env.scene.env_origins
    base_quat = robot.root_quat_w.torch
    shape = points.shape
    flat = points.reshape(shape[0], -1, 3)
    count = flat.shape[1]
    out, _ = subtract_frame_transforms(
        base_pos.repeat_interleave(count, dim=0), base_quat.repeat_interleave(count, dim=0), flat.reshape(-1, 3)
    )
    return out.reshape(shape)


def target_pose(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Target forceps: hinge position (3), heading as sin/cos (2), tilt of its axis (1). Shape (N, 6)."""
    f = target_frames(env)
    return torch.cat(
        [_in_base(env, f["hinge"]), torch.sin(f["yaw"])[:, None], torch.cos(f["yaw"])[:, None], f["axis"][:, 2:3]],
        dim=-1,
    )


def target_velocity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Linear velocity of the target forceps. Shape (N, 3)."""
    return target_frames(env)["vel"]


def slot_pose(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Target slot: hinge position when placed (3) and heading as sin/cos (2). Shape (N, 5)."""
    f = target_frames(env)
    return torch.cat(
        [_in_base(env, f["slot_hinge"]), torch.sin(f["slot_yaw"])[:, None], torch.cos(f["slot_yaw"])[:, None]], dim=-1
    )


def target_to_slot(env: ManagerBasedRLEnv) -> torch.Tensor:
    """From the target's centre to the slot centre (3) and the heading error as sin/cos (2). Shape (N, 5)."""
    f = target_frames(env)
    err = yaw_error(f)
    return torch.cat([f["slot_centre"] - f["centre"], torch.sin(err)[:, None], torch.cos(err)[:, None]], dim=-1)


def palms(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Both palm centres (6) and the vectors from them to the target's centre (6). Shape (N, 12)."""
    f = target_frames(env)
    centres = palm_centres(env)
    to_target = f["centre"][:, None, :] - centres
    return torch.cat(
        [_in_base(env, centres).reshape(env.num_envs, -1), to_target.reshape(env.num_envs, -1)], dim=-1
    )


def fingertips_to_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    """From each of the ten fingertips to the target's centre. Shape (N, 30)."""
    f = target_frames(env)
    return (f["centre"][:, None, :] - fingertips(env)).reshape(env.num_envs, -1)


def neighbours_to_slot(env: ManagerBasedRLEnv, count: int = 3) -> torch.Tensor:
    """The ``count`` other forceps nearest to the target slot: their centres relative to the slot centre.

    Zero-padded when the scene has fewer others. Shape (N, 3 * count).
    """
    state = get_state(env)
    f = target_frames(env)
    rows = torch.arange(env.num_envs, device=env.device)
    rel = centre_of(f["all_hinge"], f["all_axis"]) - f["slot_centre"][:, None, :]
    dist = torch.linalg.norm(rel, dim=-1)
    dist[rows, state.target_obj] = float("inf")
    others = min(count, state.num_forceps - 1)
    out = torch.zeros(env.num_envs, count, 3, device=env.device)
    if others > 0:
        idx = torch.topk(dist, others, dim=1, largest=False).indices
        out[:, :others] = torch.gather(rel, 1, idx[..., None].expand(-1, -1, 3))
    return out.reshape(env.num_envs, -1)
