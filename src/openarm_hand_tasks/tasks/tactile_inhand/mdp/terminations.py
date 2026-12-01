# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the in-hand tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_dropped(env: ManagerBasedRLEnv, below_table: float = 0.05, max_distance: float = 0.45) -> torch.Tensor:
    """The object fell off the table, or is far from where it can be handled."""
    p = env.scene["object"].data.root_pos_w.torch - env.scene.env_origins
    centre = torch.tensor([*L.OBJECT_TABLE_XY], device=env.device)
    far = torch.linalg.norm(p[:, :2] - centre, dim=-1) > max_distance
    return (p[:, 2] < L.TABLE_TOP_Z - below_table) | far
