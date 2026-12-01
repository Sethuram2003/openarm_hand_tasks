# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import openarm_hand_tasks.tasks  # noqa: F401

TACTILE_CFG = "openarm_hand_tasks.tasks.tactile_mapping.config.robot.env_cfg"
INHAND_CFG = "openarm_hand_tasks.tasks.tactile_inhand.config.robot.env_cfg"


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "OpenarmHandTasks-Sorting-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "openarm_hand_tasks.tasks.sorting.config.robot.env_cfg:SortingEnvCfg",
            "default_agent": "rsl_rl",
        },
        "OpenarmHandTasks-Arrange-Teacher": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "openarm_hand_tasks.tasks.arrange.config.robot.env_cfg:ArrangeTeacherEnvCfg",
            "default_agent": "rsl_rl",
        },
        "OpenarmHandTasks-Arrange-Teacher-Play": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "openarm_hand_tasks.tasks.arrange.config.robot.env_cfg:ArrangeTeacherEnvCfg_PLAY",
            "default_agent": "rsl_rl",
        },
        "OpenarmHandTasks-TactileMapping-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{TACTILE_CFG}:TactileMappingEnvCfg",
        },
        "OpenarmHandTasks-TactileMapping-Free-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{TACTILE_CFG}:TactileMappingFreeEnvCfg",
        },
        "OpenarmHandTasks-TactileGrasp-Teacher": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{INHAND_CFG}:TactileGraspEnvCfg",
            "default_agent": "rsl_rl",
        },
        "OpenarmHandTasks-TactileGrasp-Teacher-Play": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{INHAND_CFG}:TactileGraspEnvCfg_PLAY",
            "default_agent": "rsl_rl",
        },
        "OpenarmHandTasks-TactileInHand-Cube-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{INHAND_CFG}:TactileInHandEnvCfg",
        },
        "OpenarmHandTasks-TactileInHand-Ball-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": f"{INHAND_CFG}:TactileInHandBallEnvCfg",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
