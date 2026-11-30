# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""In-hand tactile exploration: pick up a cube or a ball, turn it in the right hand, feel it with both hands.

The right hand picks the object up (scripted grasp, or a policy trained with ``OpenarmHandTasks-TactileGrasp-Teacher``)
and holds it in front of the robot; its wrist turns it through a set of orientations, and at each one the left hand
closes its five fingertips around it. The ten fingertip tactile pads (Wuji Hand 2.2: normal + shear force per sensing
point), the joint encoders and the two wrist IMUs build a 3D model of the object in the holding hand's frame, shown
live in a separate window (Rerun). Run it with ``scripts/tactile_inhand_explore.py``; see ``README.md``.
"""
