# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-environment bookkeeping of the arrangement task and the poses every term needs.

The state lives on the environment as ``env.arrange`` and is created the first time any term asks for it. All
forceps start outside the container; they are placed one after another. The state holds, per environment, the order
in which the forceps are placed, the slot each one goes to, which one is the current target and since when, which
are placed, and where every forceps lay at the last reset. Positions here are in each environment's own frame
(world position minus the environment origin).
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
"""Right thumb, index, middle, ring, pinky, then the same on the left (indices 0-4 and 5-9)."""


class ArrangeState:
    """Placing order, slot assignment, current target, placed flags and reset positions for every environment."""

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
        self.order = torch.zeros(num_envs, self.num_forceps, dtype=torch.long, device=device)
        self.assigned_slot = torch.zeros(num_envs, self.num_forceps, dtype=torch.long, device=device)
        self.step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.target_obj = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.target_slot = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.target_since = torch.zeros(num_envs, dtype=torch.long, device=device)  # env.common_step_counter then
        self.placed = torch.zeros(num_envs, self.num_forceps, dtype=torch.bool, device=device)
        self.reset_pos = torch.zeros(num_envs, self.num_forceps, 3, device=device)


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


def slot_frames(slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hinge position, centre and yaw of slots given as (..., 4) rows of (x, y, z, yaw)."""
    yaw = slots[..., 3]
    axis = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], dim=-1)
    return slots[..., :3], centre_of(slots[..., :3], axis), yaw


def target_frames(env: ManagerBasedRLEnv) -> dict[str, torch.Tensor]:
    """Everything about the current target forceps and its slot, environment frame."""
    state = get_state(env)
    pos, axis, vel = forceps_frames(env)
    rows = torch.arange(env.num_envs, device=env.device)
    hinge = pos[rows, state.target_obj]
    t_axis = axis[rows, state.target_obj]
    slot_hinge, slot_centre, slot_yaw = slot_frames(state.slots[state.target_slot])
    return {
        "hinge": hinge,
        "axis": t_axis,
        "centre": centre_of(hinge, t_axis),
        "vel": vel[rows, state.target_obj],
        "yaw": yaw_of(t_axis),
        "slot_hinge": slot_hinge,
        "slot_centre": slot_centre,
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


def palm_speeds(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Linear speed of the two hand mounts, (N, 2)."""
    state = get_state(env)
    return torch.linalg.norm(env.scene["robot"].data.body_lin_vel_w.torch[:, state.palm_ids], dim=-1)


def fingertips(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Ten fingertips (right thumb..pinky, then left), (N, 10, 3), environment frame."""
    state = get_state(env)
    data = env.scene["robot"].data
    return data.body_pos_w.torch[:, state.tip_ids] - env.scene.env_origins[:, None, :]


def pinch_points(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Midpoint between thumb tip and index tip of each hand, (N, 2, 3): where a pinch from above holds."""
    tips = fingertips(env)
    return torch.stack([0.5 * (tips[:, 0] + tips[:, 1]), 0.5 * (tips[:, 5] + tips[:, 6])], dim=1)


def fingers_clear_of_target(env: ManagerBasedRLEnv, frames: dict[str, torch.Tensor], distance: float) -> torch.Tensor:
    """No fingertip within ``distance`` of the target's centre line (jaw tips to ring ends): it has been let go."""
    tips = fingertips(env)
    start = frames["hinge"] - L.FORCEPS_BACK * frames["axis"]
    seg = (L.FORCEPS_BACK + L.FORCEPS_FRONT) * frames["axis"]
    rel = tips - start[:, None, :]
    t = torch.clamp((rel * seg[:, None, :]).sum(-1) / (seg * seg).sum(-1, keepdim=True), 0.0, 1.0)
    closest = start[:, None, :] + t[..., None] * seg[:, None, :]
    return torch.linalg.norm(tips - closest, dim=-1).min(dim=1).values > distance


def in_assigned_slots(
    env: ManagerBasedRLEnv, xy_tolerance: float, yaw_tolerance: float, height_tolerance: float, max_speed: float
) -> torch.Tensor:
    """Which forceps lie in their assigned slot, nearly still, (N, K) booleans."""
    state = get_state(env)
    pos, axis, vel = forceps_frames(env)
    slot_hinge, slot_centre, slot_yaw = slot_frames(state.slots[state.assigned_slot])  # (N, K, ...)
    centre = centre_of(pos, axis)
    xy_err = torch.linalg.norm(centre[..., :2] - slot_centre[..., :2], dim=-1)
    yaw_err = torch.abs(wrap_to_pi(yaw_of(axis) - slot_yaw))
    z_err = torch.abs(pos[..., 2] - slot_hinge[..., 2])
    speed = torch.linalg.norm(vel, dim=-1)
    return (xy_err < xy_tolerance) & (yaw_err < yaw_tolerance) & (z_err < height_tolerance) & (speed < max_speed)


def target_placed(
    env: ManagerBasedRLEnv,
    frames: dict[str, torch.Tensor],
    xy_tolerance: float,
    yaw_tolerance: float,
    height_tolerance: float,
    max_speed: float,
    release_distance: float,
) -> torch.Tensor:
    """The current target lies in its slot (centre within ``xy_tolerance``, heading within ``yaw_tolerance``, on the
    basket floor, nearly still) and no fingertip touches it."""
    xy_err = torch.linalg.norm(frames["centre"][:, :2] - frames["slot_centre"][:, :2], dim=1)
    z_err = torch.abs(frames["hinge"][:, 2] - frames["slot_hinge"][:, 2])
    speed = torch.linalg.norm(frames["vel"], dim=1)
    return (
        (xy_err < xy_tolerance)
        & (torch.abs(yaw_error(frames)) < yaw_tolerance)
        & (z_err < height_tolerance)
        & (speed < max_speed)
        & fingers_clear_of_target(env, frames, release_distance)
    )


def all_placed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Every forceps has been placed, (N,) booleans."""
    return get_state(env).placed.all(dim=1)
