# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the pick-up policy: Isaac Lab's lift recipe with the fingertip pads deciding what counts as a grasp.

Isaac Lab's OpenArm lift task pays for reaching the object, for lifting it above a minimal height and for carrying it
to a commanded point (a coarse and a fine tanh kernel). With a five-finger hand, "lifted" alone also pays for knocking
the object up, so here the lift and the carry only pay while the thumb pad and another fingertip pad press on the
object (DexSuite's good-finger-contact idea, here read from the tactile pads), and touching with the pads pays a
little by itself to guide the fingers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply

from .. import layout as L
from .observations import grasp_point_w
from .sensors import read_pads

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _object_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["object"].data.root_pos_w.torch - env.scene.env_origins


def reach_grasp_point(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """The hand's grasp point near the object centre, tanh kernel."""
    d = torch.linalg.norm(grasp_point_w(env, "right") - _object_pos(env), dim=-1)
    return 1.0 - torch.tanh(d / std)


def thumb_and_finger_contact(env: ManagerBasedRLEnv, threshold: float = L.PAD_TOUCH_FORCE) -> torch.Tensor:
    """The thumb pad and at least one other fingertip pad press on the object (1/0)."""
    touching = read_pads(env, "right")["normal_force"].norm(dim=-1) > threshold
    return (touching[:, 0] & touching[:, 1:].any(dim=-1)).float()


def pad_contact_fraction(env: ManagerBasedRLEnv, threshold: float = L.PAD_TOUCH_FORCE) -> torch.Tensor:
    """Share of the five fingertip pads touching the object."""
    return (read_pads(env, "right")["normal_force"].norm(dim=-1) > threshold).float().mean(dim=-1)


def object_lifted_in_grasp(env: ManagerBasedRLEnv, minimal_height: float) -> torch.Tensor:
    """Object above the table by ``minimal_height`` while held by thumb and finger pads (1/0)."""
    lifted = _object_pos(env)[:, 2] - L.TABLE_TOP_Z > minimal_height
    return lifted.float() * thumb_and_finger_contact(env)


def object_goal_tracking(env: ManagerBasedRLEnv, std: float, minimal_height: float, command_name: str) -> torch.Tensor:
    """Object centre towards the commanded point (given in the robot base frame), while lifted in the grasp."""
    robot = env.scene["robot"].data
    cmd = env.command_manager.get_command(command_name)[:, :3]
    goal = robot.root_pos_w.torch - env.scene.env_origins + quat_apply(robot.root_quat_w.torch, cmd)
    d = torch.linalg.norm(goal - _object_pos(env), dim=-1)
    return object_lifted_in_grasp(env, minimal_height) * (1.0 - torch.tanh(d / std))
