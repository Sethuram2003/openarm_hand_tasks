# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""NVIDIA SimReady sterilizing container (container_system_sterilising_e01, CC-BY-4.0), open and fixed in place.

assets/data/steriling_container/container_open_kinematic.usda references the SimReady file and only deactivates
the lid and makes the body and the perforated sieve kinematic. It is spawned as a plain asset (AssetBaseCfg):
Isaac Lab's RigidObject expects a single rigid body and this container has two (body and sieve).
0.508 x 0.313 m, 0.147 m tall with the lid; origin at the centre of its underside.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

from openarm_hand_tasks.assets import STERILIZING_CONTAINER_OPEN_USD

STERILIZING_CONTAINER_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/SterilizingContainer",
    spawn=sim_utils.UsdFileCfg(usd_path=str(STERILIZING_CONTAINER_OPEN_USD)),
)
"""Open sterilizing container, fixed where the scene places it."""
