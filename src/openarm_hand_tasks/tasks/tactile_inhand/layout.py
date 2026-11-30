# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Layout of the in-hand tactile tasks: the grasp, where the object is held and turned, where the left hand feels.

Metres, radians (angles named ``_deg`` in degrees), one environment's frame (x away from the robot, y to its left,
z up). Robot base at (0, 0, -0.33), table top (collision) at z = -0.003, as in the sorting scene.

Everything here comes from forward/inverse kinematics on the asset's joint frames (validated against all 123
authored link poses) with joint limits, done offline:

* Grasp. The thumb pad opposes the index, middle and ring pads (MCP joints flexed about 84 deg, PIP nearly straight,
  the pinky curled out of the way). Checked against the hand's collision meshes, the four pads then just touch
  (0.2 mm) a 5 cm cube or a 6 cm ball whose centre is ``GRASP_CENTER_MOUNT`` in the hand-mount frame (about 9 cm in
  front of the palm and 7 cm along the fingers). Each pad faces the surface it touches (within 27 deg), every other
  hand link stays at least 0.5 mm clear, and every MCP keeps 0.1 rad to its limit for the squeeze. Closing from
  ``OPEN_POSTURE`` (45 % of the way from a flat hand) towards ``GRASP_POSTURE`` touches the object with the pads.
* Pick-up. The right hand reaches that grasp over an object lying at ``OBJECT_TABLE_XY`` turned by yaw -15, pitch 20,
  roll -30 deg from "palm down, fingers forward", with about 10 % joint-range margin at pre-grasp, grasp and lift.
* Holding. Carried (position and orientation blended) to ``PRESENT_POS`` the object can be turned through
  ``PRESENT_TURNS`` (roll 25..70 deg about x, pitch -30..30 deg about y) with 4 .. 19 % margin.
* Feeling. With the same grasp shape (mirrored) the left hand reaches the held object from the left, the back, the
  back left, and from above and below the back left (``FEEL_POSES``). Each pose is reachable from ``LEFT_HOME_ARM``
  through its 13 cm and 10 cm standoffs with at least 3 % joint-range margin.
"""

import math

import numpy as np

TABLE_TOP_Z = -0.003
ROBOT_BASE_Z = -0.33

FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
"""The five Wuji fingers, in the order of every per-finger array."""
HAND_PREFIX = {"right": "r", "left": "l"}

# ---------------------------------------------------------------------------
# Objects
# ---------------------------------------------------------------------------
CUBE_SIZE = 0.05
BALL_RADIUS = 0.03
OBJECT_MASS = {"cube": 0.10, "ball": 0.08}
OBJECT_TABLE_XY = (0.45, -0.20)
"""Where the object lies on the table for a pick-up (in front of the right hand)."""
OBJECT_TABLE_JITTER = 0.015

# ---------------------------------------------------------------------------
# Grasp (right hand; the left hand uses the same joint values, mirrored in space)
# ---------------------------------------------------------------------------
GRASP_CENTER_MOUNT = {"cube": (0.0059, 0.1001, -0.0760), "ball": (0.0049, 0.0844, -0.0703)}
"""Centre of the grasped object in the right hand-mount frame (``r_mount``)."""

_GRASP_CUBE = {
    "thumb_cmc_flex": 0.7785, "thumb_cmc_abd": -1.484, "thumb_mcp": 0.6676, "thumb_ip": -0.1666,
    "index_finger_mcp_flex": 1.4692, "index_finger_mcp_abd": 0.0, "index_finger_pip": -0.0367, "index_finger_dip": 0.0,
    "middle_finger_mcp_flex": 1.4698, "middle_finger_mcp_abd": 0.0,
    "middle_finger_pip": 0.1836, "middle_finger_dip": 0.0,
    "ring_finger_mcp_flex": 1.47, "ring_finger_mcp_abd": 0.0, "ring_finger_pip": 0.0098, "ring_finger_dip": 0.0,
    "pinky_mcp_flex": 1.45, "pinky_mcp_abd": 0.0, "pinky_pip": 1.7, "pinky_dip": 1.0,
}  # fmt: skip
_GRASP_BALL = {
    **_GRASP_CUBE,
    "thumb_cmc_flex": 0.8325, "thumb_mcp": 0.3831, "thumb_ip": 0.2974,
    "index_finger_mcp_flex": 1.47, "index_finger_pip": 0.1445,
    "middle_finger_mcp_flex": 1.47, "middle_finger_pip": 0.1706,
    "ring_finger_mcp_flex": 1.4307, "ring_finger_pip": 0.0775,
}  # fmt: skip
GRASP_POSTURE = {"cube": _GRASP_CUBE, "ball": _GRASP_BALL}
"""Hand joint angles (without the r_/l_ prefix) at which the pads touch the object."""

_FLAT = {name: 0.0 for name in _GRASP_CUBE}
_FLAT.update({"thumb_cmc_abd": -0.9, "pinky_mcp_flex": 1.45, "pinky_pip": 1.7, "pinky_dip": 1.0})
OPEN_POSTURE = {name: _FLAT[name] + 0.45 * (_GRASP_CUBE[name] - _FLAT[name]) for name in _GRASP_CUBE}
"""Open hand around the object: 45 % of the way from a flat hand (thumb aside) to the grasp."""
FEEL_OPEN_POSTURE = {**OPEN_POSTURE, "pinky_mcp_flex": 0.35, "pinky_pip": 0.2, "pinky_dip": 0.1}
FEEL_CLOSED_POSTURE = {**_GRASP_CUBE, "pinky_mcp_flex": 1.45, "pinky_pip": 0.05, "pinky_dip": 0.0}
"""The feeling (left) hand also closes its pinky, so all five fingertip pads can touch."""
SQUEEZE = 0.10
"""Holding: each finger closes this fraction of the open-to-grasp path beyond the point where its pad touched."""
PAD_TOUCH_FORCE = 0.12
"""Normal force [N] at which a closing finger stops."""


HAND_JOINT_NAMES = tuple(_GRASP_CUBE)
"""The 20 joints of a hand without the r_/l_ prefix, in the order of every hand joint vector."""


def hand_joint_pos(side: str, posture: dict[str, float]) -> dict[str, float]:
    """Full joint names of one hand for a posture given without prefix."""
    p = HAND_PREFIX[side]
    return {f"{p}_{name}": value for name, value in posture.items()}


def hand_joint_names(side: str) -> list[str]:
    return [f"{HAND_PREFIX[side]}_{name}" for name in HAND_JOINT_NAMES]


def squeezed(grasp: dict[str, float], open_posture: dict[str, float] = OPEN_POSTURE, squeeze: float = SQUEEZE):
    """A grasp closed further by ``squeeze`` of the open-to-grasp path: the target of a holding hand."""
    return {name: v + squeeze * (v - open_posture[name]) for name, v in grasp.items()}


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
RIGHT_PREGRASP_ARM = (0.9627, 0.6508, -1.163, 0.9648, -1.2336, 0.4633, -0.2279)
"""openarm_right_joint1..7: open hand 8 cm above the grasp of an object at OBJECT_TABLE_XY."""
RIGHT_PRESENT_ARM = (0.8827, 0.711, -1.1148, 1.5088, -1.0587, 0.3719, -0.6035)
"""openarm_right_joint1..7: object held at PRESENT_POS, turned roll 50 deg."""
_MIRROR = (-1, -1, -1, 1, -1, -1, -1)
"""Left arm joint k = _MIRROR[k] * right arm joint k gives the mirror image (hand joints keep their values)."""
LEFT_PARK_ARM = tuple(s * q for s, q in zip(_MIRROR, RIGHT_PREGRASP_ARM, strict=True))
"""openarm_left_joint1..7 out of the way (above the left half of the table)."""
LEFT_HOME_ARM = (-0.7405, -0.5894, 1.1531, 1.7663, -0.57, 0.1057, 0.9754)
"""openarm_left_joint1..7: open hand 10 cm back-left of the held object, ready to feel it."""


def arm_joint_names(side: str) -> list[str]:
    return [f"openarm_{side}_joint{k}" for k in range(1, 8)]


def arm_joint_pos(side: str, values) -> dict[str, float]:
    return {f"openarm_{side}_joint{k + 1}": float(v) for k, v in enumerate(values)}


START_JOINT_POS = {
    **arm_joint_pos("right", RIGHT_PREGRASP_ARM), **hand_joint_pos("right", OPEN_POSTURE),
    **arm_joint_pos("left", LEFT_PARK_ARM), **hand_joint_pos("left", FEEL_OPEN_POSTURE),
}  # fmt: skip
"""Robot start pose of the pick-up (also the default joint positions every task's ``joint_pos_rel`` refers to)."""


# ---------------------------------------------------------------------------
# Holding and turning, feeling
# ---------------------------------------------------------------------------
R_TOP = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
"""Right hand mount "palm down, fingers forward": mount +y (palm) -> world -z, mount -z (fingers) -> world +x."""


def rotation(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


R_GRASP = (rotation([0, 0, 1], math.radians(-15)) @ R_TOP @ rotation([1, 0, 0], math.radians(20))
           @ rotation([0, 0, 1], math.radians(-30)))  # fmt: skip
"""Right mount orientation for the pick-up from the table."""
PRESENT_POS = (0.42, -0.08, 0.20)
"""Where the held object's centre is presented to the left hand."""
PRESENT_POS_BASE = (PRESENT_POS[0], PRESENT_POS[1], PRESENT_POS[2] - ROBOT_BASE_Z)
"""The same in the robot base frame (pose commands are given there)."""
CARRY_GOAL_RANGE = ((0.36, 0.48), (-0.16, 0.0), (0.15, 0.27))
"""Pick-up training: x, y, z ranges of the commanded object position (around PRESENT_POS, 15..27 cm above the
table)."""
PRESENT_TURNS = ((50, 0), (25, 0), (25, 30), (50, 30), (70, 30), (70, 0), (70, -30), (50, -30))
"""(roll about x, pitch about y) in degrees, applied to R_TOP: the orientations the right hand turns the object to."""


def present_rotation(roll_deg: float, pitch_deg: float) -> np.ndarray:
    return rotation([1, 0, 0], math.radians(roll_deg)) @ rotation([0, 1, 0], math.radians(pitch_deg)) @ R_TOP


FEEL_POSES = (
    ("back-left", (1.0, -1.0, 0.0), 0), ("left", (0.0, -1.0, 0.0), 45), ("back-left", (1.0, -1.0, 0.0), 315),
    ("left", (0.0, -1.0, 0.0), 90), ("above back-left", (1.0, -2.0, -1.0), 45),
    ("below back-left", (1.0, -1.0, 1.0), 0), ("back", (2.0, -1.0, 0.0), 315), ("left-back", (1.0, -2.0, 0.0), 45),
)  # fmt: skip
"""(name, direction the left hand moves in towards the object, roll of the hand about it [deg]); wrist turn k uses
entries 2k and 2k + 1 (cyclically)."""
FEEL_STANDOFF = 0.10
"""The left hand starts a feel this far back along its approach direction."""


def left_grasp_center_mount(kind: str = "cube") -> np.ndarray:
    """Grasp centre in the left mount frame: the mirror image (y -> -y) of the right one."""
    return np.asarray(GRASP_CENTER_MOUNT[kind]) * np.array([1.0, -1.0, 1.0])


def feel_rotation(direction, roll_deg: float, kind: str = "cube") -> np.ndarray:
    """Left mount orientation that points the grasp centre along ``direction``, rolled about it."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    cdir = left_grasp_center_mount(kind)
    cdir = cdir / np.linalg.norm(cdir)
    v = np.cross(cdir, u)
    angle = math.acos(float(np.clip(cdir @ u, -1.0, 1.0)))
    R0 = rotation(v, angle) if np.linalg.norm(v) > 1e-9 else np.eye(3)
    return rotation(u, math.radians(roll_deg)) @ R0


IN_HAND_POSE = {
    "cube": ((0.4200, -0.0787, 0.1890), (0.3946, -0.0095, -0.1293, 0.9097)),
    "ball": ((0.4142, -0.0914, 0.1983), (0.0, 0.0, 0.0, 1.0)),
}
"""Object pose (centre, quaternion x, y, z, w) when it starts in the right hand at RIGHT_PRESENT_ARM; the cube's faces
are square to the squeeze between thumb and fingers."""
