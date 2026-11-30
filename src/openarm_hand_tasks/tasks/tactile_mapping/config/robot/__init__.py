# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

##
# Register Gym environments.
##

# Feel the shapes of a cube and a ball held in place, and watch the map build up (from the Isaac Lab checkout):
#   uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_explore.py \
#       --task OpenarmHandTasks-TactileMapping-Robot --viz kit
# Only look at the scene (arms hold still):
#   uv run isaaclab zero_agent --task OpenarmHandTasks-TactileMapping-Robot --viz kit
gym.register(
    id="OpenarmHandTasks-TactileMapping-Robot",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:TactileMappingEnvCfg"},
)

# The same with free objects that a touch can push (map + object tracking, tactile SLAM):
#   uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_explore.py \
#       --task OpenarmHandTasks-TactileMapping-Free-Robot --viz kit
gym.register(
    id="OpenarmHandTasks-TactileMapping-Free-Robot",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:TactileMappingFreeEnvCfg"},
)
