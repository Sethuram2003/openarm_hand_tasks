# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arrangement layout: the tray, its six slots and the table spots where the forceps start.

Metres and radians, in one environment's frame (x away from the robot towards the table, z up). Derived from:
  * the sorting scene: table top at z = 0 (its collision top is at z = -0.003), robot base at (0, 0, -0.33).
  * where each palm reaches facing down, 6 cm above the table (inverse kinematics on the OpenArm joint frames):
    the right palm reaches x = 0.15..0.45 at y = -0.10..-0.20, x = 0.15..0.40 at y = -0.30 and x = 0.15..0.30 out to
    y = -0.50; the left palm mirrored. The middle strip |y| < 0.10 is not reachable palm-down, so each hand works
    its own side: slots and start spots come in a right half (y < 0) and a left half (y > 0).
  * the closed artery forceps (hinge at +8 deg): 18.9 x 7.9 cm; along its +x axis (towards the rings) it runs from
    5.8 cm behind the hinge (jaw tips) to 13.1 cm in front of it (ring ends), so its centre is 3.65 cm from the
    hinge; the hinge is 2.5 mm above its underside.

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

# ---------------------------------------------------------------------------
# Tray: a floor plate and four walls (static boxes), centred in front of the robot
# ---------------------------------------------------------------------------
TRAY_CENTER_XY = (0.30, 0.0)
TRAY_INNER = (0.30, 0.42)
"""Inside size (x depth, y width): two columns of three forceps lying across the tray with 2 cm between them."""
TRAY_WALL_THICKNESS = 0.01
TRAY_WALL_HEIGHT = 0.04
"""From the table top."""
TRAY_FLOOR_THICKNESS = 0.005
TRAY_FLOOR_TOP_Z = TABLE_TOP_Z + TRAY_FLOOR_THICKNESS

# ---------------------------------------------------------------------------
# Slots: right column (indices 0-2, right hand) and left column (3-5, left hand); rings point outwards
# ---------------------------------------------------------------------------
SLOT_ROWS_X = (0.20, 0.30, 0.40)
"""Instrument centres along x: 10 cm apart for a 7.9 cm wide closed forceps."""
SLOT_COLUMN_Y = 0.105
"""Instrument centres at y = -/+0.105: an 18.9 cm forceps spans 0.011 .. 0.200, inside the 0.21 inner half-width."""


def _hinge_from_centre(x: float, y: float, yaw: float, z: float) -> tuple[float, float, float, float]:
    return (
        x - FORCEPS_CENTER_FROM_HINGE * math.cos(yaw),
        y - FORCEPS_CENTER_FROM_HINGE * math.sin(yaw),
        z,
        yaw,
    )


_SLOT_Z = TRAY_FLOOR_TOP_Z + FORCEPS_HINGE_HEIGHT
SLOTS: tuple[tuple[float, float, float, float], ...] = tuple(
    _hinge_from_centre(x, side * SLOT_COLUMN_Y, side * math.pi / 2, _SLOT_Z) for side in (-1, 1) for x in SLOT_ROWS_X
)
"""Hinge pose of a forceps resting in each slot."""
SLOT_SIDE = (0, 0, 0, 1, 1, 1)
"""0 = right column (y < 0), 1 = left column (y > 0)."""

# ---------------------------------------------------------------------------
# Start spots on the table, beside the tray: forceps pointing away from the robot, rings towards it (yaw = pi)
# ---------------------------------------------------------------------------
SPOT_CENTRE_X = 0.27
"""The instrument spans x = 0.18 .. 0.37, inside each palm's reach out to y = -/+0.45."""
_SPOT_Z = TABLE_TOP_Z + FORCEPS_HINGE_HEIGHT + 0.002  # dropped from 2 mm


def _spots(abs_ys: tuple[float, ...]) -> tuple[tuple[float, float, float, float], ...]:
    return tuple(_hinge_from_centre(SPOT_CENTRE_X, side * y, math.pi, _SPOT_Z) for side in (-1, 1) for y in abs_ys)


TRAIN_SPOTS = _spots((0.29, 0.42))
"""Training: two spots per side, 13 cm apart, so the forceps can be turned and shifted at reset without touching."""
TRAIN_SPOT_SIDE = (0, 0, 1, 1)
FILL_SPOTS = _spots((0.27, 0.36, 0.45))
"""Filling the whole tray: three spots per side, 9 cm apart (1 cm gaps), one forceps per slot."""
FILL_SPOT_SIDE = (0, 0, 0, 1, 1, 1)
FILL_ORDER = (0, 3, 1, 4, 2, 5)
"""Filling order: forceps k goes to slot k, alternating right and left hand."""
