# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fingertip tactile sensor model: what a real fingertip sensor plus the arm's joint encoders would report.

The simulator knows every contact exactly (world-frame contact point and contact force). A real fingertip sensor
only reports *where on its own surface* it is pressed (and how hard, in which direction), in its own frame; the
robot then places that reading in the world with forward kinematics of its joint encoders. This module models
that pipeline so the mapping algorithm only ever sees what the real robot would:

    p_sensor = T_ws^-1 p_world             (contact location on the pad, sensor frame)
    p_sensor += noise (tangential, depth)  (localisation error of the tactile array)
    n_sensor  = perturb(R_ws^T n_world)    (normal estimate error)
    p_hat = T_hat_ws p_sensor               (forward kinematics, optionally with encoder noise)

Contacts weaker than ``force_threshold`` are not reported, and ``dropout`` misses a fraction of real contacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import rotate_about, unit


@dataclass
class TactileNoise:
    """Noise of the simulated fingertip sensor. ``TactileNoise.ideal()`` turns everything off."""

    position_tangent_std: float = 0.0005
    """m: contact localisation error across the pad surface (a taxel pitch of about 1-2 mm)."""
    position_normal_std: float = 0.0003
    """m: depth error along the contact normal."""
    normal_std_deg: float = 3.0
    """deg: error of the reported contact normal."""
    force_threshold: float = 0.05
    """N: weakest normal force reported as a contact."""
    dropout: float = 0.0
    """Probability that a real contact is not reported."""
    kinematics_position_std: float = 0.0
    """m: error of the sensor position from forward kinematics (encoder noise, calibration)."""
    seed: int = 0

    @staticmethod
    def ideal() -> TactileNoise:
        return TactileNoise(0.0, 0.0, 0.0, force_threshold=1e-3, dropout=0.0, kinematics_position_std=0.0)


class TactileSensorModel:
    """Turns exact contacts into noisy sensor readings, expressed back in the environment frame."""

    def __init__(self, noise: TactileNoise | None = None):
        self.noise = noise or TactileNoise()
        self.rng = np.random.default_rng(self.noise.seed)

    def read(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        forces: np.ndarray,
        sensor_pos: np.ndarray,
        sensor_rot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Readings for M exact contacts.

        Args:
            points: Exact contact points, (M, 3).
            normals: Exact outward surface normals at the contacts, (M, 3).
            forces: Normal force magnitudes [N], (M,).
            sensor_pos: Position of each contact's sensor body, (M, 3).
            sensor_rot: Rotation matrix of each contact's sensor body, (M, 3, 3).

        Returns:
            Reported points (M, 3), normals (M, 3), forces (M,), and a validity mask (M,) of reported contacts.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        normals = unit(np.asarray(normals, dtype=float).reshape(-1, 3))
        forces = np.asarray(forces, dtype=float).reshape(-1)
        n = self.noise
        m = len(points)
        valid = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1) & (forces >= n.force_threshold)
        if n.dropout > 0.0:
            valid &= self.rng.random(m) >= n.dropout
        out_p = points.copy()
        out_n = normals.copy()
        for i in np.nonzero(valid)[0]:
            R = sensor_rot[i]
            p_s = R.T @ (points[i] - sensor_pos[i])
            n_s = R.T @ normals[i]
            if n.position_tangent_std > 0 or n.position_normal_std > 0:
                noise = self.rng.normal(0.0, n.position_tangent_std, 3)
                noise -= (noise @ n_s) * n_s
                noise += self.rng.normal(0.0, n.position_normal_std) * n_s
                p_s = p_s + noise
            if n.normal_std_deg > 0:
                axis = unit(np.cross(n_s, self.rng.normal(size=3)))
                n_s = unit(rotate_about(n_s, axis, math.radians(self.rng.normal(0.0, n.normal_std_deg))))
            pos = sensor_pos[i]
            if n.kinematics_position_std > 0:
                pos = pos + self.rng.normal(0.0, n.kinematics_position_std, 3)
            out_p[i] = R @ p_s + pos
            out_n[i] = R @ n_s
        return out_p, out_n, forces.copy(), valid
