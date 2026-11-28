# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the arrangement teacher.

Shaped like Isaac Lab's lift task (reach the object, lift it, track the goal with a coarse and a fine tanh kernel),
for the current target forceps and its slot in the container. Goal tracking is staged because the container has a
14 cm rim: away from the slot the goal is a point above the slot, clear of the rim; within a few centimetres of the
slot (seen from above) the goal is the slot itself, and that stage always pays more, so going down is never worse.
Every forceps lying placed in its slot pays a bonus each step; pushing the waiting forceps around and moving a hand
faster than a person normally does are penalised.

The stages only ever pay more as the work goes on (the rule ManiSkill's staged dense rewards follow): the lift term
keeps paying while the forceps is lowered over its slot onto the basket floor, and the bonus of a placed forceps is
at least the most the current target's terms pay together, so letting go and moving on is never worse than holding
the forceps in its slot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .state import get_state, in_assigned_slots, palm_speeds, pinch_points, target_frames, yaw_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reach_target(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Nearest pinch point (between thumb tip and index tip) to the target's centre, tanh kernel."""
    f = target_frames(env)
    dist = torch.linalg.norm(pinch_points(env) - f["centre"][:, None, :], dim=-1).min(dim=1).values
    return 1.0 - torch.tanh(dist / std)


def target_lifted(env: ManagerBasedRLEnv, minimal_height: float, above_xy: float) -> torch.Tensor:
    """Target's centre more than ``minimal_height`` above the table top, or over its slot.

    Over the slot (within ``above_xy``, seen from above) it keeps paying while the forceps is lowered: the basket
    floor lies below ``minimal_height``, and putting the forceps down must not cost the lift reward.
    """
    f = target_frames(env)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    return ((f["centre"][:, 2] - L.TABLE_TOP_Z > minimal_height) | (xy < above_xy)).float()


def slot_tracking(
    env: ManagerBasedRLEnv, std: float, minimal_height: float, above_xy: float, clearance: float
) -> torch.Tensor:
    """Staged goal tracking with a tanh kernel, while the target is lifted or above its slot.

    Farther than ``above_xy`` from the slot (seen from above): towards the point ``clearance`` above the rim, over
    the slot; reward in [0, 1]. Within ``above_xy``: towards the slot itself; reward 1 + [0, 1].
    """
    f = target_frames(env)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    via = f["slot_centre"].clone()
    via[:, 2] = L.CONTAINER_RIM_Z + clearance
    to_via = 1.0 - torch.tanh(torch.linalg.norm(via - f["centre"], dim=1) / std)
    to_slot = 2.0 - torch.tanh(torch.linalg.norm(f["slot_centre"] - f["centre"], dim=1) / std)
    above = xy < above_xy
    lifted = f["centre"][:, 2] - L.TABLE_TOP_Z > minimal_height
    return (lifted | above).float() * torch.where(above, to_slot, to_via)


def slot_fine(env: ManagerBasedRLEnv, std: float, above_xy: float) -> torch.Tensor:
    """Target's centre to the slot centre, narrow tanh kernel, once above the slot."""
    f = target_frames(env)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    dist = torch.linalg.norm(f["slot_centre"] - f["centre"], dim=1)
    return (xy < above_xy).float() * (1.0 - torch.tanh(dist / std))


def slot_alignment(env: ManagerBasedRLEnv, std: float, near_xy: float) -> torch.Tensor:
    """Heading of the target against the slot's, tanh kernel; only within ``near_xy`` of the slot."""
    f = target_frames(env)
    xy = torch.linalg.norm(f["slot_centre"][:, :2] - f["centre"][:, :2], dim=1)
    return (xy < near_xy).float() * (1.0 - torch.tanh(torch.abs(yaw_error(f)) / std))


def placed_count(
    env: ManagerBasedRLEnv, xy_tolerance: float, yaw_tolerance: float, height_tolerance: float, max_speed: float
) -> torch.Tensor:
    """Number of placed forceps still lying in their slots."""
    state = get_state(env)
    in_slot = in_assigned_slots(env, xy_tolerance, yaw_tolerance, height_tolerance, max_speed)
    return (state.placed & in_slot).float().sum(dim=1)


def others_displaced(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """How far (beyond ``threshold``) the waiting forceps were pushed from where the reset put them, summed (m)."""
    state = get_state(env)
    f = target_frames(env)
    moved = torch.clamp(torch.linalg.norm(f["all_hinge"] - state.reset_pos, dim=-1) - threshold, min=0.0)
    rows = torch.arange(env.num_envs, device=env.device)
    waiting = ~state.placed
    waiting[rows, state.target_obj] = False
    return (moved * waiting.float()).sum(dim=1)


def hand_overspeed(env: ManagerBasedRLEnv, max_speed: float) -> torch.Tensor:
    """How much faster than ``max_speed`` (m/s) the hands move, summed over both hands."""
    return torch.clamp(palm_speeds(env) - max_speed, min=0.0).sum(dim=1)
