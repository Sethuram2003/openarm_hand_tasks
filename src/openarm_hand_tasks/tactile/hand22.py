# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wuji Hand 2.2 fingertip tactile modules and wrist IMU: what the real hand streams, and how to read it.

The real hand (``wuji_hand2_driver``, ``wuji_msgs/msg/FingertipTactile``) streams, for each of the five fingertips,

* ``point_forces``: a 3-axis force vector [N] at every sensing point of the fingertip pad (normal + shear),
* ``total_force``: their sum [N], and ``temperature`` [deg C];

and from the wrist a 6-axis IMU (accelerometer [m/s^2] + gyroscope [rad/s], about 100 Hz, no orientation).

The number and placement of the sensing points is defined by the device at run time (``info_digest``) and is not
published; :class:`PadModel` is a configurable stand-in: a capsule fitted to the Hand 2.2 pad collider with a grid of
sensing points on its palmar side. Set ``n_around``/``n_along``/``n_tip`` to your hand's layout (count the
``point_forces`` of ``ros2 topic echo /fingertip_tactile/index --once``) and replace the point positions with Wuji's
when you have them.

:func:`simulate_fingertip` turns a simulated contact into such a reading (the contact force spread over the sensing
points around the contact, plus noise); :func:`decode_fingertip` turns a reading - simulated or from the real hand -
into a contact: the centre of pressure on the pad surface, the touched surface's normal and the normal force. The
mapping code only ever uses decoded readings, so it runs unchanged on the real hand.

Conventions: pad frame = the ``*_tip_sensor_frame`` link (finger along -z; the pad is on +y on the right hand and on
-y on the left hand, whose frames are mirror images); point forces are the forces the touched surface applies to the
pad (they point into the pad).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
"""Fingertip order of every per-finger array."""


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass
class PadModel:
    """Capsule model of a fingertip pad with its sensing points (pad frame, metres)."""

    a: np.ndarray
    """Axis start (towards the distal joint)."""
    b: np.ndarray
    """Axis end (centre of the rounded tip)."""
    radius: float
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    """(P, 3) sensing point positions on the pad surface."""
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    """(P, 3) outward pad-surface normals at the sensing points."""
    palm: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    """Direction the pad faces (its palmar side), pad frame."""

    def axis_point(self, p: np.ndarray) -> np.ndarray:
        """Closest point on the capsule axis to ``p`` (..., 3)."""
        ab = self.b - self.a
        t = np.clip(((p - self.a) @ ab) / (ab @ ab), 0.0, 1.0)
        return self.a + np.asarray(t)[..., None] * ab

    def surface_normal(self, p: np.ndarray) -> np.ndarray:
        """Outward pad-surface normal at the surface point nearest ``p``."""
        d = p - self.axis_point(p)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        fallback = np.broadcast_to(self.palm, d.shape)
        return np.where(n > 1e-9, d / np.maximum(n, 1e-12), fallback)

    def project(self, p: np.ndarray) -> np.ndarray:
        """Nearest point on the pad surface."""
        return self.axis_point(p) + self.radius * self.surface_normal(p)


def wuji22_pad_model(finger: str = "index", n_around: int = 4, n_along: int = 4, n_tip: int = 4,
                     side: str = "right") -> PadModel:  # fmt: skip
    """Pad model of a Hand 2.2 fingertip from its collider (index/middle/ring/pinky alike; the thumb is larger).

    The pad collider of the right hand's fingers spans x = +-7.9 mm, y = -6.9..9.4 mm, z = -25.8..-5.1 mm in the pad
    frame; the thumb's x = +-9.9 mm, y = -7.8..11.4 mm, z = -30.2..-4.7 mm. The left hand's are the mirror images
    (y -> -y). Sensing points: ``n_around`` x ``n_along`` on the palmar half of the cylinder plus ``n_tip`` on the
    palmar half of the rounded tip.
    """
    if finger == "thumb":
        r, y0, z_top, z_end = 0.0096, 0.0018, -0.0060, -0.0302
    else:
        r, y0, z_top, z_end = 0.0080, 0.0013, -0.0055, -0.0258
    a = np.array([0.0, y0, z_top])
    b = np.array([0.0, y0, z_end + r])
    pts, nrm = [], []
    angles = np.linspace(-1.1, 1.1, n_around)  # around +y (palmar side), +-63 deg
    for z in np.linspace(a[2], b[2], n_along):
        for t in angles:
            n = np.array([math.sin(t), math.cos(t), 0.0])
            pts.append(np.array([0.0, y0, z]) + r * n)
            nrm.append(n)
    for k in range(n_tip):  # on the tip hemisphere, between the palmar side and the very tip
        t = (k + 1) / (n_tip + 1) * (math.pi / 2)
        n = np.array([0.0, math.cos(t), -math.sin(t)])
        pts.append(b + r * n)
        nrm.append(n)
    if side == "left":
        m = np.array([1.0, -1.0, 1.0])
        return PadModel(a * m, b * m, r, np.array(pts) * m, np.array(nrm) * m, np.array([0.0, -1.0, 0.0]))
    return PadModel(a, b, r, np.array(pts), np.array(nrm))


@dataclass
class FingertipTactile:
    """One fingertip reading, as in ``wuji_msgs/msg/FingertipTactile`` (pad frame)."""

    point_forces: np.ndarray
    """(P, 3) force at each sensing point [N]."""
    total_force: np.ndarray
    """(3,) sum of the point forces [N]."""
    temperature: float = 30.0


@dataclass
class FingertipContact:
    """A decoded fingertip contact (pad frame)."""

    in_contact: bool
    point: np.ndarray
    """Contact location on the pad surface."""
    normal: np.ndarray
    """Outward normal of the touched surface (points from the object towards the pad)."""
    force: float
    """Normal force [N]."""
    total_force: np.ndarray


def simulate_fingertip(
    pad: PadModel,
    contact_point: np.ndarray | None,
    force: np.ndarray | None,
    sigma: float = 0.003,
    noise_std: float = 0.004,
    rng: np.random.Generator | None = None,
) -> FingertipTactile:
    """Reading of a pad touched at ``contact_point`` with ``force`` (both pad frame); ``None`` = untouched.

    The force is spread over the sensing points with a Gaussian kernel of width ``sigma`` around the contact, like
    the elastomer of a real taxel array spreads a contact, and every point gets Gaussian noise of ``noise_std`` N.
    """
    P = len(pad.points)
    f = np.zeros((P, 3))
    if contact_point is not None and force is not None and np.all(np.isfinite(contact_point)):
        d2 = ((pad.points - np.asarray(contact_point)) ** 2).sum(1)
        w = np.exp(-0.5 * d2 / sigma**2)
        if w.sum() < 1e-9:  # contact away from every sensing point: give it to the nearest one
            w = np.zeros(P)
            w[int(np.argmin(d2))] = 1.0
        f = (w / w.sum())[:, None] * np.asarray(force, dtype=float)[None, :]
    if noise_std > 0:
        rng = rng or np.random.default_rng()
        f = f + rng.normal(0.0, noise_std, f.shape)
    return FingertipTactile(f, f.sum(0))


def decode_fingertip(pad: PadModel, reading: FingertipTactile, threshold: float = 0.05) -> FingertipContact:
    """Contact location (centre of pressure projected on the pad), surface normal and normal force of a reading."""
    f = np.asarray(reading.point_forces, dtype=float)
    total = f.sum(0)
    # pressing forces point into the pad: their component along the inward surface normal at each point
    press = np.clip(-(f * pad.normals).sum(1), 0.0, None)
    if press.sum() < threshold:
        return FingertipContact(False, np.zeros(3), np.zeros(3), 0.0, total)
    cop = (press[:, None] * pad.points).sum(0) / press.sum()
    point = pad.project(cop)
    n_pad = pad.surface_normal(point)  # out of the pad, towards the object
    normal_force = float(max(-(total @ n_pad), 0.0))
    # the touched surface's outward normal is opposite to the pad's
    return FingertipContact(normal_force >= threshold, point, -n_pad, normal_force, total)


class ImuMonitor:
    """Wrist IMU processing: impacts (a sudden change of acceleration), stillness, the direction of gravity.

    For a fixed-base arm the hand pose comes from the joint encoders, so the IMU is used for what encoders cannot
    see: the jolt of a fingertip touching or of an object slipping, and - while the hand is still - which way gravity
    points in the hand, which together with the fingertip forces gives the held object's weight.
    """

    def __init__(self, impact_threshold: float = 2.5, still_gyro: float = 0.05, still_acc: float = 0.3,
                 window: int = 15):  # fmt: skip
        self.impact_threshold = impact_threshold
        self.still_gyro = still_gyro
        self.still_acc = still_acc
        self.acc = deque(maxlen=window)
        self.gyro = deque(maxlen=window)
        self.events: list[tuple[float, str, float]] = []
        self._last_acc: np.ndarray | None = None

    def update(self, t: float, acc: np.ndarray, gyro: np.ndarray) -> str | None:
        acc, gyro = np.asarray(acc, float), np.asarray(gyro, float)
        event = None
        if self._last_acc is not None:
            jump = float(np.linalg.norm(acc - self._last_acc))
            if jump > self.impact_threshold:
                event = "impact"
                self.events.append((t, event, jump))
        self._last_acc = acc
        self.acc.append(acc)
        self.gyro.append(gyro)
        return event

    @property
    def still(self) -> bool:
        if len(self.acc) < self.acc.maxlen:
            return False
        a = np.array(self.acc)
        return bool(np.max(np.linalg.norm(np.array(self.gyro), axis=1)) < self.still_gyro
                    and np.max(np.linalg.norm(a - a.mean(0), axis=1)) < self.still_acc)  # fmt: skip

    @property
    def up(self) -> np.ndarray:
        """Unit 'up' in the IMU frame: a resting accelerometer measures the reaction to gravity."""
        if not self.acc:
            return np.array([0.0, 0.0, 1.0])
        return _unit(np.mean(np.array(self.acc), axis=0))


def estimate_mass(holding_forces_world: np.ndarray, gravity: float = 9.81) -> float:
    """Mass [kg] of an object held still by fingertips only: the forces it applies to the pads sum to its weight."""
    total = np.asarray(holding_forces_world, dtype=float).reshape(-1, 3).sum(0)
    return float(max(-total[2], 0.0) / gravity)
