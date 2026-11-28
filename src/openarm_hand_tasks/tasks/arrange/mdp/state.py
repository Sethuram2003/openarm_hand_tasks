# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-environment bookkeeping of the arrangement task and the poses every term needs.

The state lives on the environment as ``env.arrange`` and is created the first time any term asks for it: which
forceps is the target, which slot it goes to, which forceps are already placed (filling the whole tray) and where
every forceps was put at the last reset. All positions here are in each environment's own frame (world position
minus the environment origin); the robot base sits at a fixed pose in that frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, wrap_to_pi

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

PALM_BODIES = ("r_mount", "l_mount")
"""Wuji hand mounts: origin at the centre of the mounting face, fingers along -z."""
PALM_OFFSET = 0.09
"""m from the mount along the fingers (-z) to the middle of the palm."""
FINGERTIP_BODIES = tuple(
    f"{side}_{finger}"
    for side in ("r", "l")
    for finger in ("thumb_tip", "index_finger_tip", "middle_finger_tip", "ring_finger_tip", "pinky_tip")
)


class ArrangeState:
    """Target forceps, target slot, placed flags and reset positions for every environment."""

    def __init__(self, env: ManagerBasedRLEnv):
        device = env.device
        num_envs = env.num_envs
        self.names = sorted(
            (name for name in env.scene.articulations.keys() if name.startswith("forceps_")),
            key=lambda name: int(name.split("_")[1]),
        )
        self.num_forceps = len(self.names)
        self.body_ids: list[int] = []
        self.root_is_left: list[bool] = []
        for name in self.names:
            asset = env.scene[name]
            self.body_ids.append(asset.find_bodies(L.FORCEPS_BODY)[0][0])
            # PhysX picks the articulation root link; if it is the other half, its yaw differs by the hinge angle
            self.root_is_left.append(asset.body_names[0] != L.FORCEPS_BODY)
        robot = env.scene["robot"]
        self.palm_ids = robot.find_bodies(list(PALM_BODIES), preserve_order=True)[0]
        self.tip_ids = robot.find_bodies(list(FINGERTIP_BODIES), preserve_order=True)[0]
        self.slots = torch.tensor(L.SLOTS, dtype=torch.float32, device=device)  # (S, 4): hinge x, y, z, yaw
        self.target_obj = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.target_slot = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.placed = torch.zeros(num_envs, self.num_forceps, dtype=torch.bool, device=device)
        self.reset_pos = torch.zeros(num_envs, self.num_forceps, 3, device=device)
        self.fill_step = torch.zeros(num_envs, dtype=torch.long, device=device)


def get_state(env: ManagerBasedRLEnv) -> ArrangeState:
    """The task state of ``env``, created on first use."""
    state = getattr(env, "arrange", None)
    if state is None:
        state = ArrangeState(env)
        env.arrange = state
    return state


def forceps_frames(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hinge position, unit +x axis (towards the rings) and linear velocity of every forceps, each (N, K, 3)."""
    state = get_state(env)
    origins = env.scene.env_origins
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=env.device)
    pos, axis, vel = [], [], []
    for name, body_id in zip(state.names, state.body_ids):
        data = env.scene[name].data
        pos.append(data.body_pos_w.torch[:, body_id] - origins)
        axis.append(quat_apply(data.body_quat_w.torch[:, body_id], x_axis))
        vel.append(data.body_lin_vel_w.torch[:, body_id])
    return torch.stack(pos, dim=1), torch.stack(axis, dim=1), torch.stack(vel, dim=1)


def centre_of(hinge_pos: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Centre of a closed forceps from its hinge position and +x axis."""
    return hinge_pos + L.FORCEPS_CENTER_FROM_HINGE * axis


def yaw_of(axis: torch.Tensor) -> torch.Tensor:
    """Heading of the instrument's +x axis in the horizontal plane."""
    return torch.atan2(axis[..., 1], axis[..., 0])


def target_frames(env: ManagerBasedRLEnv) -> dict[str, torch.Tensor]:
    """Everything about the current target forceps and its slot, each (N, ...), environment frame."""
    state = get_state(env)
    pos, axis, vel = forceps_frames(env)
    rows = torch.arange(env.num_envs, device=env.device)
    hinge = pos[rows, state.target_obj]
    t_axis = axis[rows, state.target_obj]
    slot = state.slots[state.target_slot]  # (N, 4)
    slot_yaw = slot[:, 3]
    slot_axis = torch.stack([torch.cos(slot_yaw), torch.sin(slot_yaw), torch.zeros_like(slot_yaw)], dim=-1)
    return {
        "hinge": hinge,
        "axis": t_axis,
        "centre": centre_of(hinge, t_axis),
        "vel": vel[rows, state.target_obj],
        "yaw": yaw_of(t_axis),
        "slot_hinge": slot[:, :3],
        "slot_centre": centre_of(slot[:, :3], slot_axis),
        "slot_yaw": slot_yaw,
        "all_hinge": pos,
        "all_axis": axis,
        "all_vel": vel,
    }


def yaw_error(frames: dict[str, torch.Tensor]) -> torch.Tensor:
    """Signed heading error of the target forceps relative to its slot, in [-pi, pi]."""
    return wrap_to_pi(frames["yaw"] - frames["slot_yaw"])


def palm_centres(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Middle of the right and left palm, (N, 2, 3), environment frame."""
    state = get_state(env)
    data = env.scene["robot"].data
    mount_pos = data.body_pos_w.torch[:, state.palm_ids]
    mount_quat = data.body_quat_w.torch[:, state.palm_ids]
    offset = torch.tensor([0.0, 0.0, -PALM_OFFSET], device=env.device)
    return mount_pos + quat_apply(mount_quat, offset) - env.scene.env_origins[:, None, :]


def fingertips(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Ten fingertips (right thumb..pinky, then left), (N, 10, 3), environment frame."""
    state = get_state(env)
    data = env.scene["robot"].data
    return data.body_pos_w.torch[:, state.tip_ids] - env.scene.env_origins[:, None, :]


def placed_in_slot(
    env: ManagerBasedRLEnv,
    frames: dict[str, torch.Tensor],
    xy_tolerance: float,
    yaw_tolerance: float,
    height_tolerance: float,
    max_speed: float,
    release_distance: float,
) -> torch.Tensor:
    """The target lies in its slot: centre within ``xy_tolerance``, heading within ``yaw_tolerance``, resting on the
    tray floor, nearly still, and no palm within ``release_distance`` of it (let go)."""
    xy_err = torch.linalg.norm(frames["centre"][:, :2] - frames["slot_centre"][:, :2], dim=1)
    z_err = torch.abs(frames["hinge"][:, 2] - frames["slot_hinge"][:, 2])
    speed = torch.linalg.norm(frames["vel"], dim=1)
    palm_dist = torch.linalg.norm(palm_centres(env) - frames["centre"][:, None, :], dim=-1).min(dim=1).values
    return (
        (xy_err < xy_tolerance)
        & (torch.abs(yaw_error(frames)) < yaw_tolerance)
        & (z_err < height_tolerance)
        & (speed < max_speed)
        & (palm_dist > release_distance)
    )
