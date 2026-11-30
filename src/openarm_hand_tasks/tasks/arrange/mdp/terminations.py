# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the arrangement teacher."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .state import all_placed, get_state, target_frames

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_dropped(
    env: ManagerBasedRLEnv, below_table: float, table_half_width: float, table_near_x: float, table_far_x: float
) -> torch.Tensor:
    """The current target fell off the table: below its top by ``below_table`` or outside its outline."""
    c = target_frames(env)["centre"]
    return (
        (c[:, 2] < L.TABLE_TOP_Z - below_table)
        | (torch.abs(c[:, 1]) > table_half_width)
        | (c[:, 0] < table_near_x)
        | (c[:, 0] > table_far_x)
    )


def target_timeout(env: ManagerBasedRLEnv, seconds: float) -> torch.Tensor:
    """The current target has not been placed within ``seconds`` of becoming the target.

    Timed with the environment's step counter, not the episode length: RSL-RL starts training with random episode
    lengths (``init_at_random_ep_len``), which would make every first target look overdue.
    """
    state = get_state(env)
    elapsed = (env.common_step_counter - state.target_since).float() * env.step_dt
    return ~all_placed(env) & (elapsed > seconds)
