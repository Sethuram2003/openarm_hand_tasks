# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tactile shape mapping: build a 3D model of unknown objects from fingertip touch alone (no vision).

Framework-agnostic (numpy + torch, no simulator imports) so the same code can run on the simulated and on the real
OpenArm + Wuji hands. The pieces:

* :mod:`.sensor_model` - what a fingertip sensor + joint encoders report (sensor-frame contact location, noise).
* :mod:`.gpis`         - Gaussian-process implicit surface: shape + uncertainty from contacts, normals, free space.
* :mod:`.shapes`       - shape recognition: sphere / box / cylinder fits, "this is a 5 cm cube".
* :mod:`.surface`      - marching tetrahedra (mesh of the implicit surface) and primitive meshes.
* :mod:`.mapper`       - the incremental, object-centric map with object tracking (tactile SLAM).
* :mod:`.explorer`     - the exploration skill: search, guarded touches, next-best-touch selection.
* :mod:`.evaluation`   - comparison with the true objects (simulation only).
* :mod:`.hand22`       - Wuji Hand 2.2 fingertip readings (per-point forces) and wrist IMU: simulate, decode, monitor.
* :mod:`.live_view`    - the live 3D view of a map in its own window (Rerun, or matplotlib).

"""

from .evaluation import evaluate_object
from .explorer import ExplorationAgent, ExplorerConfig, HandReading
from .geometry import ApproachCone, direction
from .gpis import GPIS, GPISConfig
from .mapper import MapConfig, ObjectModel, TactileMap
from .sensor_model import TactileNoise, TactileSensorModel
from .shapes import ShapeEstimate, fit_shapes

__all__ = [
    "ApproachCone",
    "ExplorationAgent",
    "ExplorerConfig",
    "GPIS",
    "GPISConfig",
    "HandReading",
    "MapConfig",
    "ObjectModel",
    "ShapeEstimate",
    "TactileMap",
    "TactileNoise",
    "TactileSensorModel",
    "direction",
    "evaluate_object",
    "fit_shapes",
]
