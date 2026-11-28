# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the arrangement teacher.

Shaped like Isaac Lab's lift task (reach the object, lift it, track the goal with a coarse and a fine tanh kernel),
with the goal being the slot on the tray floor: goal tracking stays on while the forceps is lifted or already above
its slot, the heading is rewarded near the slot, and placing it (resting in the slot, let go) gives a bonus.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .state import get_state, palm_centres, placed_in_slot, target_frames, yaw_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reach_target(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Nearest palm to the target's centre, tanh kernel."""
    f = target_frames(env)
    dist = torch.linalg.norm(palm_centres(env) - f["centre"][:, None, :], dim=-1).min(dim=1).values
    return 1.0 - torch.tanh(dist / std)


def target_lifted(env: ManagerBasedRLEnv, minimal_height: float) -> torch.Tensor:
    """Target's centre more than ``minimal_height`` above the table top."""
    f = target_frames(env)
    return (f["centre"][:, 2] - L.TABLE_TOP_Z > minimal_height).float()


def slot_tracking(env: ManagerBasedRLEnv, std: float, minimal_height: float, near_xy: float) -> torch.Tensor:
    """Target's centre to the slot centre, tanh kernel; while lifted or already within ``near_xy`` of the slot."""
    f = target_frames(env)
    dist = torch.linalg.norm(f["slot_centre"] - f["centre"], dim=1)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    active = (f["centre"][:, 2] - L.TABLE_TOP_Z > minimal_height) | (xy < near_xy)
    return active.float() * (1.0 - torch.tanh(dist / std))


def slot_alignment(env: ManagerBasedRLEnv, std: float, near_xy: float) -> torch.Tensor:
    """Heading of the target against the slot's, tanh kernel; only within ``near_xy`` of the slot."""
    f = target_frames(env)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    return (xy < near_xy).float() * (1.0 - torch.tanh(torch.abs(yaw_error(f)) / std))


def placed_bonus(
    env: ManagerBasedRLEnv,
    xy_tolerance: float,
    yaw_tolerance: float,
    height_tolerance: float,
    max_speed: float,
    release_distance: float,
) -> torch.Tensor:
    """1 when the target lies in its slot and is let go (see :func:`placed_in_slot`)."""
    f = target_frames(env)
    return placed_in_slot(env, f, xy_tolerance, yaw_tolerance, height_tolerance, max_speed, release_distance).float()


def others_displaced(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """How far (beyond ``threshold``) the other forceps were pushed from where the reset put them, summed (m)."""
    state = get_state(env)
    f = target_frames(env)
    moved = torch.linalg.norm(f["all_hinge"] - state.reset_pos, dim=-1)  # (N, K)
    moved = torch.clamp(moved - threshold, min=0.0)
    rows = torch.arange(env.num_envs, device=env.device)
    moved[rows, state.target_obj] = 0.0
    return moved.sum(dim=1)
