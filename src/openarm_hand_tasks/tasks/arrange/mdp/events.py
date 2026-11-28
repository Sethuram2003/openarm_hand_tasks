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
from .state import get_state, placed_in_slot, target_frames

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_arrangement(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    spot_set: str = "train",
    clutter_in_slot_prob: float = 0.5,
    spot_xy_jitter: float = 0.015,
    spot_yaw_jitter: float = 0.17,
    slot_xy_jitter: float = 0.004,
    slot_yaw_jitter: float = 0.05,
):
    """Put every forceps down closed and pick the target and its slot.

    ``spot_set="train"``: forceps_0 is the target. A side (right or left hand) is drawn, then a free slot and a start
    spot on that side. Every other forceps is clutter: with ``clutter_in_slot_prob`` it lies already arranged in
    another slot, otherwise on another start spot.

    ``spot_set="fill"``: forceps k lies on fill spot k, the tray is empty, and the targets follow ``FILL_ORDER``
    (forceps k into slot k); :func:`advance_fill_target` moves to the next one when a forceps is placed.
    """
    state = get_state(env)
    device = env.device
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=device)
    num = len(env_ids)
    if num == 0:
        return
    spots = L.TRAIN_SPOTS if spot_set == "train" else L.FILL_SPOTS
    spot_side = L.TRAIN_SPOT_SIDE if spot_set == "train" else L.FILL_SPOT_SIDE
    num_forceps = state.num_forceps
    num_slots = len(L.SLOTS)
    if spot_set == "fill" and num_forceps != len(L.FILL_SPOTS):
        raise ValueError(f"Filling the tray needs {len(L.FILL_SPOTS)} forceps, the scene has {num_forceps}.")
    if spot_set == "train" and num_forceps - 1 > (num_slots - 1) + (len(spots) - 1):
        raise ValueError(f"Too many forceps ({num_forceps}) for the free slots and start spots.")

    poses = torch.zeros(num, num_forceps, 4)  # hinge x, y, z, yaw in the environment frame
    target_obj, target_slot = [], []
    for row in range(num):
        if spot_set == "fill":
            for k in range(num_forceps):
                x, y, z, yaw = spots[k]
                poses[row, k] = torch.tensor(
                    [
                        x + random.uniform(-spot_xy_jitter, spot_xy_jitter),
                        y + random.uniform(-spot_xy_jitter, spot_xy_jitter),
                        z,
                        yaw + random.uniform(-spot_yaw_jitter, spot_yaw_jitter),
                    ]
                )
            target_obj.append(L.FILL_ORDER[0])
            target_slot.append(L.FILL_ORDER[0])
            continue

        side = random.randrange(2)
        slot = random.choice([s for s in range(num_slots) if L.SLOT_SIDE[s] == side])
        spot = random.choice([p for p in range(len(spots)) if spot_side[p] == side])
        free_slots = [s for s in range(num_slots) if s != slot]
        free_spots = [p for p in range(len(spots)) if p != spot]
        random.shuffle(free_slots)
        random.shuffle(free_spots)
        placements = [("spot", spot)]
        for _ in range(1, num_forceps):
            in_slot = (random.random() < clutter_in_slot_prob and free_slots) or not free_spots
            placements.append(("slot", free_slots.pop()) if in_slot else ("spot", free_spots.pop()))
        for k, (kind, index) in enumerate(placements):
            x, y, z, yaw = L.SLOTS[index] if kind == "slot" else spots[index]
            xy_j, yaw_j = (slot_xy_jitter, slot_yaw_jitter) if kind == "slot" else (spot_xy_jitter, spot_yaw_jitter)
            poses[row, k] = torch.tensor(
                [
                    x + random.uniform(-xy_j, xy_j),
                    y + random.uniform(-xy_j, xy_j),
                    z,
                    yaw + random.uniform(-yaw_j, yaw_j),
                ]
            )
        target_obj.append(0)
        target_slot.append(slot)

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

    state.target_obj[env_ids] = torch.tensor(target_obj, dtype=torch.long, device=device)
    state.target_slot[env_ids] = torch.tensor(target_slot, dtype=torch.long, device=device)
    state.placed[env_ids] = False
    state.fill_step[env_ids] = 0
    state.reset_pos[env_ids] = poses[:, :, :3]


def advance_fill_target(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    xy_tolerance: float = 0.02,
    yaw_tolerance: float = math.radians(15.0),
    height_tolerance: float = 0.01,
    max_speed: float = 0.05,
    release_distance: float = 0.07,
):
    """Filling the whole tray: once the target forceps lies in its slot, make the next one in ``FILL_ORDER`` the
    target. Runs as an interval event."""
    state = get_state(env)
    device = env.device
    selected = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    if env_ids is None or isinstance(env_ids, slice):
        selected[:] = True
    else:
        selected[env_ids] = True
    frames = target_frames(env)
    done = selected & placed_in_slot(
        env, frames, xy_tolerance, yaw_tolerance, height_tolerance, max_speed, release_distance
    )
    rows = done.nonzero(as_tuple=True)[0]
    if len(rows) == 0:
        return
    state.placed[rows, state.target_obj[rows]] = True
    order = torch.tensor(L.FILL_ORDER, dtype=torch.long, device=device)
    step = torch.clamp(state.fill_step[rows] + 1, max=len(L.FILL_ORDER) - 1)
    state.fill_step[rows] = step
    state.target_obj[rows] = order[step]
    state.target_slot[rows] = order[step]
