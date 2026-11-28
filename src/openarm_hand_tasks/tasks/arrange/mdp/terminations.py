# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the arrangement teacher."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .state import placed_in_slot, target_frames

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_dropped(
    env: ManagerBasedRLEnv, below_table: float, table_half_width: float, table_far_x: float
) -> torch.Tensor:
    """The target fell off the table: below its top by ``below_table`` or outside its outline."""
    c = target_frames(env)["centre"]
    return (c[:, 2] < L.TABLE_TOP_Z - below_table) | (torch.abs(c[:, 1]) > table_half_width) | (c[:, 0] > table_far_x)


def target_placed(
    env: ManagerBasedRLEnv,
    xy_tolerance: float,
    yaw_tolerance: float,
    height_tolerance: float,
    max_speed: float,
    release_distance: float,
) -> torch.Tensor:
    """Success: the target lies in its slot and is let go."""
    f = target_frames(env)
    return placed_in_slot(env, f, xy_tolerance, yaw_tolerance, height_tolerance, max_speed, release_distance)
