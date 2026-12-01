# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small geometry helpers shared by the tactile modules (numpy, float64, no simulator imports).

Conventions: metres and radians unless a name ends in ``_deg``. Directions are unit 3-vectors. An *approach
direction* is the direction the fingertip travels in, so it points *into* the surface it is about to touch.
Its *elevation* is the angle below the horizontal (90 deg = straight down) and its *azimuth* is the heading of
its horizontal part (0 deg = +x, away from the robot; +90 deg = +y, to the robot's left).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalise vectors along the last axis."""
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def direction(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit approach direction from its elevation below the horizontal and its travel azimuth."""
    e, a = math.radians(elevation_deg), math.radians(azimuth_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)])


def elevation_azimuth(d: np.ndarray) -> tuple[float, float]:
    """Inverse of :func:`direction`: (elevation, azimuth) in degrees."""
    d = unit(d)
    elevation = math.degrees(math.asin(float(np.clip(-d[2], -1.0, 1.0))))
    azimuth = math.degrees(math.atan2(d[1], d[0])) if abs(d[2]) < 1.0 - 1e-9 else 0.0
    return elevation, azimuth


def rotate_about(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation of ``v`` about unit ``axis`` by ``angle``."""
    axis = unit(axis)
    return v * math.cos(angle) + np.cross(axis, v) * math.sin(angle) + axis * (axis @ v) * (1.0 - math.cos(angle))


def turn_towards(a: np.ndarray, b: np.ndarray, max_angle: float) -> np.ndarray:
    """Rotate unit vector ``a`` towards unit vector ``b`` by at most ``max_angle`` (on the great circle)."""
    a, b = unit(a), unit(b)
    angle = math.acos(float(np.clip(a @ b, -1.0, 1.0)))
    if angle <= max_angle or angle < 1e-9:
        return b
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:  # opposite: any perpendicular axis
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
    return unit(rotate_about(a, axis, max_angle))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Angle (rad) between two directions."""
    return math.acos(float(np.clip(unit(a) @ unit(b), -1.0, 1.0)))


def perpendicular_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to ``d``; the first one is horizontal when possible."""
    d = unit(d)
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([0.0, 1.0, 0.0])
    e1 = unit(e1)
    return e1, unit(np.cross(d, e1))


def mirror_y(v: np.ndarray) -> np.ndarray:
    """Mirror a point or direction in the robot's sagittal plane (y -> -y)."""
    v = np.array(v, dtype=float)
    v[..., 1] *= -1.0
    return v


@dataclass
class ApproachCone:
    """Approach directions one arm can use with its index fingertip, from the reachability study.

    Elevations are below the horizontal, azimuths are travel headings in the environment frame (see module doc).
    """

    elevation_min_deg: float = 25.0
    elevation_max_deg: float = 70.0
    azimuth_min_deg: float = -30.0
    azimuth_max_deg: float = 30.0

    def contains(self, d: np.ndarray, tol_deg: float = 1e-6) -> bool:
        el, az = elevation_azimuth(d)
        return (
            self.elevation_min_deg - tol_deg <= el <= self.elevation_max_deg + tol_deg
            and self.azimuth_min_deg - tol_deg <= az <= self.azimuth_max_deg + tol_deg
        )

    def clip(self, d: np.ndarray) -> np.ndarray:
        """Closest direction inside the cone (clipping elevation and azimuth separately)."""
        el, az = elevation_azimuth(d)
        el = float(np.clip(el, self.elevation_min_deg, self.elevation_max_deg))
        az = float(np.clip(az, self.azimuth_min_deg, self.azimuth_max_deg))
        return direction(el, az)

    def grid(self, n_elevation: int = 5, n_azimuth: int = 5) -> np.ndarray:
        """Evenly spread directions over the cone, (n_elevation * n_azimuth, 3)."""
        els = np.linspace(self.elevation_min_deg, self.elevation_max_deg, n_elevation)
        azs = np.linspace(self.azimuth_min_deg, self.azimuth_max_deg, n_azimuth)
        return np.array([direction(e, a) for e in els for a in azs])


def voxel_downsample(points: np.ndarray, voxel: float, keep: str = "last") -> np.ndarray:
    """Indices of one point per voxel of size ``voxel`` (the last or the first one that fell into it)."""
    if len(points) == 0:
        return np.zeros(0, dtype=int)
    keys = np.floor(np.asarray(points) / voxel).astype(np.int64)
    order = np.arange(len(points))[::-1] if keep == "last" else np.arange(len(points))
    _, first = np.unique(keys[order], axis=0, return_index=True)
    return np.sort(order[first])
