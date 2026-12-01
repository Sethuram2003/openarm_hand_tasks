# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the fingertip IK action term."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.managers.action_manager import ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .fingertip_ik import FingertipIKAction


@configclass
class FingertipIKActionCfg(ActionTermCfg):
    """Fingertip position + finger direction targets for one arm, solved by 5-DoF differential IK.

    The action is ``(x, y, z, ax, ay, az)`` in the robot base frame: where the probing point of the fingertip
    should be and which way the finger should point. The roll of the hand about the finger is left free and the
    arm's two redundant degrees of freedom are used to stay near the start pose. An all-zero action (or a
    direction of zero length) holds the fingertip where it is, so the zero agent keeps the start pose.
    """

    class_type: type[FingertipIKAction] | str = "{DIR}.fingertip_ik:FingertipIKAction"

    joint_names: list[str] = MISSING
    """Arm joints driven by the term."""
    body_name: str = MISSING
    """Fingertip body (the pad link)."""
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Probing point in the fingertip body frame [m]."""
    finger_axis: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Finger pointing direction in the fingertip body frame."""
    damping: float = 0.02
    """Damped-least-squares damping."""
    axis_weight: float = 0.3
    """Weight of the finger-direction error (rad) against the position error (m)."""
    posture_gain: float = 0.1
    """Null-space pull towards the start pose per physics step."""
    max_joint_step: float = 0.02
    """Largest joint position change commanded per physics step [rad]."""
    max_position_error: float = 0.03
    """Position errors are clipped to this per step [m] (smooth motion towards far targets)."""
