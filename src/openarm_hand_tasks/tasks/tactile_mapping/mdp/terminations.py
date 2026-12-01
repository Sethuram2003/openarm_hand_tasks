# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the tactile mapping task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L
from .tactile import OBJECT_NAMES

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def object_off_table(env: ManagerBasedEnv, below: float = 0.05) -> torch.Tensor:
    """An object was pushed off the table (its centre dropped ``below`` under the table top)."""
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in OBJECT_NAMES:
        z = env.scene[name].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        out |= z < L.TABLE_TOP_Z - below
    return out
