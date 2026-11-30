# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Wuji Hand 2.2 sensors in simulation: five fingertip tactile pads and a wrist IMU per hand.

* Fingertip pads: the real Hand 2.2 has a tactile module on each fingertip pad (the ``*_tip_sensor_frame`` link) and
  nowhere else, so each pad carries one contact sensor filtered against the object (one sensor body per sensor,
  as PhysX's filtered contact reporting needs). Each reports the normal and the friction (shear) force, as the real
  module's 3-axis point forces do; with ``contact_points`` also where the contact is, which the tactile skill turns
  into the Wuji ``point_forces`` (the pick-up policy only needs the forces).
* Wrist IMU: an Isaac Lab IMU on ``*_wrist_imu_frame`` (accelerometer with the gravity reaction, gyroscope), like
  the real 6-axis IMU.

The readers below return torch tensors in the world frame (positions relative to each environment's origin).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.sensors import ContactSensorCfg, ImuCfg

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def pad_sensor_name(side: str, finger: str) -> str:
    return f"pad_{L.HAND_PREFIX[side]}_{finger}"


def pad_body_name(side: str, finger: str) -> str:
    return f"{L.HAND_PREFIX[side]}_{finger}_tip_sensor_frame"


def imu_sensor_name(side: str) -> str:
    return f"imu_{L.HAND_PREFIX[side]}"


def pad_sensor_cfgs(sides=("right",), contact_points: bool = False) -> dict[str, ContactSensorCfg]:
    """One contact sensor per fingertip pad of the given hands, filtered against the object."""
    cfgs = {}
    for side in sides:
        for finger in L.FINGERS:
            cfgs[pad_sensor_name(side, finger)] = ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/wuji_{side}_hand/{pad_body_name(side, finger)}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                track_contact_points=contact_points,
                track_friction_forces=True,
                max_contact_data_count_per_prim=16 if contact_points else 4,
            )
    return cfgs


def imu_cfgs(sides=("right",)) -> dict[str, ImuCfg]:
    return {
        imu_sensor_name(side): ImuCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/wuji_{side}_hand/{L.HAND_PREFIX[side]}_wrist_imu_frame"
        )
        for side in sides
    }


def _ids(env: ManagerBasedEnv, side: str) -> dict:
    cache = env.__dict__.setdefault("_tactile_inhand_ids", {})
    if side not in cache:
        robot = env.scene["robot"]
        p = L.HAND_PREFIX[side]
        cache[side] = {
            "pads": robot.find_bodies([pad_body_name(side, f) for f in L.FINGERS], preserve_order=True)[0],
            "mount": robot.find_bodies(f"{p}_mount")[0][0],
            "imu": robot.find_bodies(f"{p}_wrist_imu_frame")[0][0],
            "arm": robot.find_joints([f"openarm_{side}_joint{k}" for k in range(1, 8)], preserve_order=True)[0],
            "hand": robot.find_joints([f"{p}_{name}" for name in L.GRASP_POSTURE["cube"]], preserve_order=True)[0],
        }
    return cache[side]


def joint_ids(env: ManagerBasedEnv, side: str, part: str) -> list[int]:
    """Joint indices of ``part`` ("arm" or "hand") of one side, in layout order."""
    return _ids(env, side)[part]


def body_id(env: ManagerBasedEnv, side: str, part: str) -> int:
    """Body index of the hand ``mount`` or the wrist ``imu`` link of one side."""
    return _ids(env, side)[part]


def mount_pose_w(env: ManagerBasedEnv, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Hand mount position (N, 3) relative to the env origin and orientation (N, 4) xyzw."""
    data = env.scene["robot"].data
    i = _ids(env, side)["mount"]
    return data.body_pos_w.torch[:, i] - env.scene.env_origins, data.body_quat_w.torch[:, i]


def read_pads(env: ManagerBasedEnv, side: str) -> dict[str, torch.Tensor]:
    """Pad readings of one hand: ``force`` (N, 5, 3) on each pad from the object (normal + friction),
    ``normal_force`` (N, 5, 3), ``point`` (N, 5, 3) contact location (NaN: no contact or not tracked), pad ``pos``
    (N, 5, 3) and ``quat`` (N, 5, 4). The sign of the forces is the simulator's; use their direction relative to the
    pad, not their sign."""
    data = env.scene["robot"].data
    ids = _ids(env, side)["pads"]
    normals, frictions, points = [], [], []
    for finger in L.FINGERS:
        sd = env.scene.sensors[pad_sensor_name(side, finger)].data
        fn = sd.normal_force_matrix_w.torch[:, 0, 0]
        normals.append(fn)
        ff = sd.friction_force_matrix_w
        frictions.append(ff.torch[:, 0, 0] if ff is not None else torch.zeros_like(fn))
        cp = sd.contact_pos_w
        points.append(cp.torch[:, 0, 0] if cp is not None else torch.full_like(fn, float("nan")))
    origins = env.scene.env_origins[:, None, :]
    normal = torch.stack(normals, dim=1)
    return {
        "normal_force": normal,
        "force": normal + torch.stack(frictions, dim=1),
        "point": torch.stack(points, dim=1) - origins,
        "pos": data.body_pos_w.torch[:, ids] - origins,
        "quat": data.body_quat_w.torch[:, ids],
    }


def imu_pose_w(env: ManagerBasedEnv, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrist IMU link position (N, 3) relative to the env origin and orientation (N, 4) xyzw (forward kinematics)."""
    data = env.scene["robot"].data
    i = _ids(env, side)["imu"]
    return data.body_pos_w.torch[:, i] - env.scene.env_origins, data.body_quat_w.torch[:, i]


def read_imu(env: ManagerBasedEnv, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Accelerometer (N, 3) [m/s^2] and gyroscope (N, 3) [rad/s] of one wrist IMU, sensor frame."""
    d = env.scene.sensors[imu_sensor_name(side)].data
    return d.lin_acc_b.torch, d.ang_vel_b.torch
