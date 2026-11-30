# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset and sequencing events of the arrangement task."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .state import get_state, target_frames, target_placed

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_HALF_LEN = L.FORCEPS_CENTER_FROM_HINGE + L.FORCEPS_BACK  # 0.0945: the closed instrument is symmetric about its centre


def _corners(cx: float, cy: float, yaw: float, inflate: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = _HALF_LEN + inflate, L.FORCEPS_HALF_WIDTH + inflate
    return [(cx + a * hl * c - b * hw * s, cy + a * hl * s + b * hw * c) for a in (-1, 1) for b in (-1, 1)]


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    """Separating-axis test of two rectangles given by their corners (axes from their edges)."""
    for poly in (a, b):
        for i, j in ((0, 1), (0, 2)):
            ax, ay = poly[j][0] - poly[i][0], poly[j][1] - poly[i][1]
            pa = [ax * x + ay * y for x, y in a]
            pb = [ax * x + ay * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _sample_side(side: int, yaw_jitter: float, max_tries: int) -> list[tuple[float, float, float]]:
    """Centres (x, y) and yaw of the inner and the outer forceps on one side (side -1: right, +1: left)."""
    rim = L.CONTAINER_HALF_OUTER[1] + L.START_CLEARANCE
    for _ in range(max_tries):
        poses, corners = [], []
        for y_lo, y_hi in L.START_CENTRE_ABS_Y:
            cx = random.uniform(*L.START_CENTRE_X)
            cy = side * random.uniform(y_lo, y_hi)
            yaw = random.choice((0.0, math.pi)) + random.uniform(-yaw_jitter, yaw_jitter)
            poses.append((cx, cy, yaw))
            corners.append(_corners(cx, cy, yaw, 0.0))
        clear_of_rim = all(min(abs(y) for _, y in c) >= rim for c in corners)
        on_table = all(max(abs(y) for _, y in c) <= 0.62 and min(x for x, _ in c) >= 0.115 for c in corners)
        apart = not _overlap(
            _corners(*poses[0], 0.5 * L.START_CLEARANCE), _corners(*poses[1], 0.5 * L.START_CLEARANCE)
        )
        if clear_of_rim and on_table and apart:
            return poses
    # fallback: both straight, rings towards the robot
    return [(0.285, side * 0.31, math.pi), (0.285, side * 0.415, math.pi)]


def reset_arrangement(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    yaw_jitter: float = L.START_YAW_JITTER,
    max_tries: int = 50,
):
    """Lay all forceps out closed on the table beside the container, at random, and plan the placing.

    Two forceps per side (an inner and an outer one), each at a random spot and turn (rings towards the robot or
    away from it), apart from each other and clear of the container. Which forceps lies where is random. Each side's
    forceps go into that side's slots, the one placed first into the far row; the sides alternate, starting at
    random. The first forceps of that order becomes the target.
    """
    state = get_state(env)
    device = env.device
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=device)
    num = len(env_ids)
    if num == 0:
        return
    if state.num_forceps != 4:
        raise ValueError(f"The arrangement needs 4 forceps (two per hand), the scene has {state.num_forceps}.")

    poses = torch.zeros(num, 4, 4)  # per forceps asset: hinge x, y, z, yaw (environment frame)
    order = torch.zeros(num, 4, dtype=torch.long)
    assigned = torch.zeros(num, 4, dtype=torch.long)
    for row in range(num):
        assets = list(range(4))
        random.shuffle(assets)  # which asset lies where
        firsts, seconds = [], []
        for side_index, side in enumerate((-1, 1)):  # right, left
            spots = _sample_side(side, yaw_jitter, max_tries)
            side_assets = assets[2 * side_index : 2 * side_index + 2]
            for asset, (cx, cy, yaw) in zip(side_assets, spots):
                poses[row, asset] = torch.tensor(
                    [
                        cx - L.FORCEPS_CENTER_FROM_HINGE * math.cos(yaw),
                        cy - L.FORCEPS_CENTER_FROM_HINGE * math.sin(yaw),
                        L.START_Z,
                        yaw,
                    ]
                )
            random.shuffle(side_assets)  # which of the two is placed first
            far_slot, near_slot = (0, 1) if side_index == 0 else (2, 3)
            assigned[row, side_assets[0]] = far_slot
            assigned[row, side_assets[1]] = near_slot
            firsts.append(side_assets[0])
            seconds.append(side_assets[1])
        if random.random() < 0.5:
            firsts.reverse()
            seconds.reverse()
        order[row] = torch.tensor([firsts[0], firsts[1], seconds[0], seconds[1]])

    poses = poses.to(device)
    origins = env.scene.env_origins[env_ids]
    zeros = torch.zeros(num, device=device)
    for k, name in enumerate(state.names):
        asset = env.scene[name]
        # the articulation root may be the other half, turned by the (closed) hinge angle
        yaw = poses[:, k, 3] + (L.FORCEPS_CLOSED_ANGLE if state.root_is_left[k] else 0.0)
        quat = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)  # (x, y, z, w)
        asset.write_root_pose_to_sim_index(
            root_pose=torch.cat([poses[:, k, :3] + origins, quat], dim=-1), env_ids=env_ids
        )
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=device), env_ids=env_ids)
        joint_pos = torch.full((num, asset.num_joints), L.FORCEPS_CLOSED_ANGLE, device=device)
        asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)
        # the hinge drive must hold the closed angle: Isaac Lab 3 starts joint targets at zero (8 deg open)
        asset.actuators.target_command.set_position_index(value=joint_pos, env_ids=env_ids)

    order = order.to(device)
    assigned = assigned.to(device)
    state.order[env_ids] = order
    state.assigned_slot[env_ids] = assigned
    state.step[env_ids] = 0
    state.target_obj[env_ids] = order[:, 0]
    state.target_slot[env_ids] = assigned.gather(1, order[:, :1]).squeeze(1)
    state.target_since[env_ids] = env.common_step_counter
    state.placed[env_ids] = False
    state.reset_pos[env_ids] = poses[:, :, :3]


def advance_target(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    xy_tolerance: float = 0.02,
    yaw_tolerance: float = math.radians(15.0),
    height_tolerance: float = 0.01,
    max_speed: float = 0.05,
    release_distance: float = 0.03,
):
    """Once the target forceps lies in its slot and is let go, mark it placed and make the next one the target.

    Runs as an interval event. After the last forceps the target stays on it.
    """
    state = get_state(env)
    device = env.device
    selected = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    if env_ids is None or isinstance(env_ids, slice):
        selected[:] = True
    else:
        selected[env_ids] = True
    frames = target_frames(env)
    done = (
        selected
        & ~state.placed.all(dim=1)
        & target_placed(env, frames, xy_tolerance, yaw_tolerance, height_tolerance, max_speed, release_distance)
    )
    rows = done.nonzero(as_tuple=True)[0]
    if len(rows) == 0:
        return
    state.placed[rows, state.target_obj[rows]] = True
    nxt = state.step[rows] + 1
    more = nxt < state.num_forceps
    rows, nxt = rows[more], nxt[more]
    if len(rows) == 0:
        return
    state.step[rows] = nxt
    state.target_obj[rows] = state.order[rows, nxt]
    state.target_slot[rows] = state.assigned_slot[rows, state.target_obj[rows]]
    state.target_since[rows] = env.common_step_counter
