# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tactile mapping skill: feel the 3D shape of unknown objects with the fingertip sensors only (no vision).

A small cube lies in front of the right hand and a ball in front of the left hand. Each index fingertip searches
its part of the table, touches the object it finds again and again, and a tactile map (``openarm_hand_tasks.tactile``)
turns the touches into a 3D surface with uncertainty and a recognised shape ("cube 5.0 cm", "ball 6.0 cm").
Run it with ``scripts/tactile_explore.py``; see ``README.md`` (Tactile mapping) for details.
"""
