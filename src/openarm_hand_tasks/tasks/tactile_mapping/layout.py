# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tactile mapping layout: the two objects, where each hand works, the pointing hand, the start pose.

Metres and radians, in one environment's frame (x away from the robot towards the table, y to the robot's left,
z up). Derived from:
  * the sorting scene: table top at z = 0 (its collision top at z = -0.003), robot base at (0, 0, -0.33).
  * the Wuji hand USD: each fingertip pad is a collider on the ``*_tip_sensor_frame`` link (same frame as the
    distal phalanx; the finger points along its -z, the pad bulges towards +y). The probing point (TCP) is the
    rounded end of the index pad, ``TCP_OFFSET`` in that frame.
  * a reachability study on the asset's joint frames (forward kinematics validated against all 123 authored link
    poses, then damped-least-squares IK with the same 5-DoF fingertip task the action term runs, from the start
    pose, via the same transit waypoints the exploration uses, checking joint limits and that the hand stays 8 mm
    above the table and 6 mm clear of the object): with the objects about 0.45 m in front of the robot and 0.20 m
    to each side, every index fingertip reaches its object with approach directions of 25..70 deg below the
    horizontal and headings of -30..+30 deg (0 = away from the robot). Pointing straight down is not reachable in
    a comfortable pose with this 20 cm hand, and objects closer to the robot need the elbow at its limit.
  * the mirror symmetry of the robot: the left arm's joints 1, 2, 3, 5, 6, 7 are the negated right ones (joint 4
    keeps its sign); all hand joints keep their values (checked to 0.00 mm on the asset).
"""

import math

TABLE_TOP_Z = -0.003
"""Collision top of the Seattle lab table (placed at z = 0)."""

# ---------------------------------------------------------------------------
# Objects
# ---------------------------------------------------------------------------
CUBE_SIZE = 0.05
"""Edge of the small cube [m]."""
BALL_RADIUS = 0.03
"""Radius of the ball [m] (6 cm, a little smaller than a tennis ball)."""
CUBE_MASS = 0.12
BALL_MASS = 0.08
CUBE_REGION = (0.45, -0.20)
"""Centre of the right hand's part of the table, where the cube is placed."""
BALL_REGION = (0.45, 0.20)
"""Centre of the left hand's part of the table, where the ball is placed."""
PLACEMENT_JITTER = 0.02
"""Objects are placed this far (each of x, y) around their region centre at random at every reset."""
CUBE_YAW_RANGE = (-math.pi / 4, math.pi / 4)
"""Random turn of the cube at every reset (a cube's shape repeats every 90 deg)."""
SEARCH_HALF = (0.04, 0.04)
"""Half size (x, y) of the area each hand searches."""

# ---------------------------------------------------------------------------
# Fingertip probe
# ---------------------------------------------------------------------------
FINGERTIP_BODY = {"right": "r_index_finger_tip_sensor_frame", "left": "l_index_finger_tip_sensor_frame"}
TCP_OFFSET = (0.0, 0.0015, -0.0235)
"""Probing point in the fingertip-pad frame: the rounded end of the pad."""
FINGER_AXIS = (0.0, 0.0, -1.0)
"""Pointing direction of the finger in the pad frame."""
APPROACH_ELEVATION_DEG = (25.0, 70.0)
APPROACH_AZIMUTH_DEG = (-30.0, 30.0)

# ---------------------------------------------------------------------------
# Hands: index finger pointing, the other fingers curled into the palm, the thumb tucked against them
# ---------------------------------------------------------------------------
_INDEX = {"mcp_flex": 0.0, "mcp_abd": 0.0, "pip": 0.10, "dip": 0.05}
_CURLED = {"mcp_flex": 1.45, "mcp_abd": 0.0, "pip": 1.70, "dip": 1.00}
_THUMB = {"cmc_flex": -0.3, "cmc_abd": 0.4, "mcp": 0.8, "ip": 0.4}
"""The curled fingers end 8.8 cm and the tucked thumb 7.1 cm behind the probing point along the finger, within
3.6 cm of its line: only the index fingertip meets a surface first."""


def _hand(side: str) -> dict[str, float]:
    q = {f"{side}_index_finger_{k}": v for k, v in _INDEX.items()}
    for finger in ("middle_finger", "ring_finger", "pinky"):
        q.update({f"{side}_{finger}_{k}": v for k, v in _CURLED.items()})
    q.update({f"{side}_thumb_{k}": v for k, v in _THUMB.items()})
    return q


POINTING_HAND = {**_hand("r"), **_hand("l")}

# ---------------------------------------------------------------------------
# Arms: start (home) pose, index fingertip 7 cm above and 7 cm in front of the object's top, pointing 45 deg down
# ---------------------------------------------------------------------------
HOME_RIGHT_ARM = (0.984, 1.109, -1.162, 2.046, 1.105, -0.475, -1.063)
"""openarm_right_joint1..7 [rad]: index fingertip at (0.379, -0.200, 0.118), pointing forward 45 deg down."""
_MIRROR = (-1, -1, -1, 1, -1, -1, -1)
HOME_LEFT_ARM = tuple(s * q for s, q in zip(_MIRROR, HOME_RIGHT_ARM, strict=True))
"""openarm_left_joint1..7 [rad]: the mirror image (fingertip at (0.378, 0.202, 0.116))."""

START_JOINT_POS = {
    **{f"openarm_right_joint{k + 1}": v for k, v in enumerate(HOME_RIGHT_ARM)},
    **{f"openarm_left_joint{k + 1}": v for k, v in enumerate(HOME_LEFT_ARM)},
    **POINTING_HAND,
}
