# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arrangement layout: the sterilizing container, its four slots, where the forceps start and the robot's start pose.

Metres and radians, in one environment's frame (x away from the robot towards the table, z up). Derived from:
  * the sorting scene: table top at z = 0 (its collision top is at z = -0.003), robot base at (0, 0, -0.33).
  * the NVIDIA SimReady container (container_system_sterilising_e01, lid removed): 50.8 x 31.4 cm outside, rim
    14.2 cm above its underside; its perforated basket floor is 44.4 x 25.0 cm with its top 2.44 cm above the
    underside. Turned 90 deg so its long side faces the robot, the floor holds two columns of two closed forceps
    (one column per hand) with 4.6 cm between rows; three rows would leave only 6 mm.
  * reach of the OpenArm arms (inverse kinematics on the asset's joint frames). The middle strip |y| < 0.10 is not
    reachable palm-down, so each hand works its own side. With the fingers pointing down (a pinch from above, the
    forearm kept above the rim) the right hand reaches every slot of its column and the table beside the container
    for x = 0.24..0.33 out to y = -0.43; the left hand mirrored.
  * the closed artery forceps (hinge at +8 deg): 18.9 x 7.9 cm; along its +x axis (towards the rings) it runs from
    5.8 cm behind the hinge (jaw tips) to 13.1 cm in front of it (ring ends); its centre is 3.65 cm from the hinge;
    the hinge is 2.5 mm above its underside.

Poses below are (x, y, z, yaw) of the forceps hinge, the origin of its handleRight body, whose +x points to its rings.
"""

import math

TABLE_TOP_Z = -0.003
"""Collision top of the Seattle lab table (placed at z = 0)."""

# ---------------------------------------------------------------------------
# Artery forceps (instrument_artery_forceps_b01), closed
# ---------------------------------------------------------------------------
FORCEPS_BODY = "handleRight_01_obj_00"
"""The half that defines the instrument frame: origin at the hinge, +x towards its ring."""
FORCEPS_HINGE = "joint_handleLeft_01_joint_00"
FORCEPS_CLOSED_ANGLE = 0.1396
"""rad: the hinge's upper limit (+8 deg), jaws closed (locked)."""
FORCEPS_CENTER_FROM_HINGE = 0.0365
"""m along the instrument +x: centre of the closed instrument."""
FORCEPS_HINGE_HEIGHT = 0.0025
"""m: hinge above the instrument's underside when it lies flat."""
FORCEPS_BACK, FORCEPS_FRONT = 0.058, 0.131
"""m from the hinge to the jaw tips (-x) and to the ring ends (+x)."""
FORCEPS_HALF_WIDTH = 0.0395
"""m: half of the 7.9 cm width of the closed instrument."""
NUM_FORCEPS = 4

# ---------------------------------------------------------------------------
# Container: SimReady container_system_sterilising_e01, lid off, fixed (kinematic), long side facing the robot
# ---------------------------------------------------------------------------
CONTAINER_POS = (0.29, 0.0, TABLE_TOP_Z)
"""Centre of its underside, on the table. Its near rim is at x = 0.133, 3.8 cm in front of the robot's torso."""
CONTAINER_ROT = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
"""(x, y, z, w): 90 deg about z, the container's long axis along y."""
CONTAINER_HALF_OUTER = (0.157, 0.254)
"""Outer half size (x, y) after turning."""
CONTAINER_RIM_Z = TABLE_TOP_Z + 0.142
CONTAINER_FLOOR_HALF = (0.125, 0.222)
"""Half size (x, y) of the basket floor after turning."""
CONTAINER_FLOOR_TOP_Z = TABLE_TOP_Z + 0.0244

# ---------------------------------------------------------------------------
# Slots: two columns (right hand y < 0, left hand y > 0) of two rows; forceps lie across, rings outwards
# ---------------------------------------------------------------------------
SLOT_ROWS_X = (0.3525, 0.2275)
"""Instrument centres along x, far row first: 12.5 cm apart for a 7.9 cm wide forceps (4.6 cm between them)."""
SLOT_COLUMN_Y = 0.11
"""Instrument centres at y = -/+0.11: an 18.9 cm forceps spans |y| = 0.016 .. 0.205, inside the 0.222 floor."""


def _hinge_from_centre(x: float, y: float, yaw: float, z: float) -> tuple[float, float, float, float]:
    return (
        x - FORCEPS_CENTER_FROM_HINGE * math.cos(yaw),
        y - FORCEPS_CENTER_FROM_HINGE * math.sin(yaw),
        z,
        yaw,
    )


SLOTS: tuple[tuple[float, float, float, float], ...] = tuple(
    _hinge_from_centre(x, side * SLOT_COLUMN_Y, side * math.pi / 2, CONTAINER_FLOOR_TOP_Z + FORCEPS_HINGE_HEIGHT)
    for side in (-1, 1)
    for x in SLOT_ROWS_X
)
"""Hinge pose of a forceps resting in each slot: 0 right far, 1 right near, 2 left far, 3 left near."""
SLOT_SIDE = (0, 0, 1, 1)
"""0 = right column (y < 0, right hand), 1 = left column (y > 0, left hand)."""

# ---------------------------------------------------------------------------
# Start: two forceps per side on the table beside the container, placed at random at every reset
# ---------------------------------------------------------------------------
START_CENTRE_X = (0.24, 0.33)
"""Range of instrument centres along x (the fingers-down reach beside the container)."""
START_CENTRE_ABS_Y = ((0.300, 0.320), (0.400, 0.430))
"""Ranges of |y| of the instrument centres: the inner forceps and the outer one on each side."""
START_YAW_JITTER = 0.12
"""rad: random turn around lying straight (rings towards the robot or, flipped, away from it)."""
START_CLEARANCE = 0.01
"""m kept between two forceps, and between a forceps and the container rim."""
START_Z = TABLE_TOP_Z + FORCEPS_HINGE_HEIGHT + 0.002
"""Hinge height at the start: dropped from 2 mm."""

# ---------------------------------------------------------------------------
# Robot start pose: forearms level and pointing forward 21 cm above the table, palms facing each other
# ---------------------------------------------------------------------------
START_JOINT_POS = {
    "openarm_right_joint1": math.pi / 4,
    "openarm_left_joint1": -math.pi / 4,
    "openarm_(left|right)_joint[2-3]": 0.0,
    "openarm_(left|right)_joint4": math.pi / 4,
    "openarm_right_joint5": -1.5,
    "openarm_left_joint5": 1.5,
    "openarm_(left|right)_joint[6-7]": 0.0,
    "[lr]_.*": 0.0,
}
"""Shoulders 45 deg forward and elbows 45 deg: the forearms, wrists and hands clear the container rim by 3 cm."""

# ---------------------------------------------------------------------------
# Normal human speed
# ---------------------------------------------------------------------------
HUMAN_ARM_JOINT_SPEED = {"openarm_(left|right)_joint[1-4]": 1.0, "openarm_(left|right)_joint[5-7]": 1.5}
"""rad/s: shoulder and elbow, wrist. About 0.5 m/s at the hand with the arm's lever arms."""
HUMAN_FINGER_JOINT_SPEED = 3.0
"""rad/s: closing the hand takes about half a second."""
HUMAN_HAND_SPEED = 0.5
"""m/s: hand speeds above this are penalised."""
