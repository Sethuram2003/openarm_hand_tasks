# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

# Train the pick-up teacher (right hand, cube or ball, fingertip pads + wrist IMU + exact object state):
#   uv run isaaclab train --rl_library rsl_rl --task OpenarmHandTasks-TactileGrasp-Teacher --num_envs 1024
gym.register(
    id="OpenarmHandTasks-TactileGrasp-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TactileGraspEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TactileGraspPPORunnerCfg",
    },
)

# Watch a checkpoint (also exports it to <run>/exported/policy.pt for the in-hand exploration):
#   uv run isaaclab play --rl_library rsl_rl --task OpenarmHandTasks-TactileGrasp-Teacher-Play --viz kit \
#       --checkpoint latest
gym.register(
    id="OpenarmHandTasks-TactileGrasp-Teacher-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TactileGraspEnvCfg_PLAY",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TactileGraspPPORunnerCfg",
    },
)

# Hold the cube in the right hand, turn it, feel it with both hands; the 3D model builds up live in a Rerun window:
#   uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_inhand_explore.py \
#       --task OpenarmHandTasks-TactileInHand-Cube-Robot --viz kit --live rerun
gym.register(
    id="OpenarmHandTasks-TactileInHand-Cube-Robot",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:TactileInHandEnvCfg"},
)

# The same with the ball:
#   uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_inhand_explore.py \
#       --task OpenarmHandTasks-TactileInHand-Ball-Robot --viz kit --live rerun
gym.register(
    id="OpenarmHandTasks-TactileInHand-Ball-Robot",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:TactileInHandBallEnvCfg"},
)
