# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

# Train the teacher (one forceps at a time, four per environment):
#   uv run isaaclab train --rl_library rsl_rl --task OpenarmHandTasks-Arrange-Teacher --num_envs 1024
gym.register(
    id="OpenarmHandTasks-Arrange-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ArrangeTeacherEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArrangeTeacherPPORunnerCfg",
    },
)

# Watch a teacher checkpoint on the training task:
#   uv run isaaclab play --rl_library rsl_rl --task OpenarmHandTasks-Arrange-Teacher-Play --viz kit --checkpoint latest
gym.register(
    id="OpenarmHandTasks-Arrange-Teacher-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ArrangeTeacherEnvCfg_PLAY",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArrangeTeacherPPORunnerCfg",
    },
)

# Fill the whole tray with the same policy (six forceps, one after another):
#   uv run isaaclab play --rl_library rsl_rl --task OpenarmHandTasks-Arrange-Fill-Play --viz kit --checkpoint latest
gym.register(
    id="OpenarmHandTasks-Arrange-Fill-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ArrangeFillEnvCfg_PLAY",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArrangeTeacherPPORunnerCfg",
    },
)
