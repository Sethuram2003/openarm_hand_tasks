# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fingertip tactile sensors of the Wuji hands, and reading them.

Every finger has two sensing links: its fingertip pad (``*_tip_sensor_frame``, the collider on the palmar side of
the distal phalanx) and the distal phalanx itself (nail side and tip); the index finger also senses on its middle
phalanx, which can touch first when it pokes at a shallow angle. Each link carries one Isaac Lab contact sensor,
filtered against the two objects so that PhysX reports where the contact is: filtered contact reporting needs one
sensor body per sensor (see Isaac Lab's PhysX ``ContactSensor``), hence one sensor per link, 22 in total.

:func:`read_fingertips` turns the sensor data into what a fingertip sensor reports: per sensor, whether it is
touching an object, the contact location, the outward surface normal (the direction of the normal contact force,
oriented from the object towards the finger) and the normal force, plus the total normal force from anything
(the table too), which the exploration uses to stop. Which object is touched is returned for evaluation only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.math import quat_apply

from .. import layout as L

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

OBJECT_NAMES = ("cube", "ball")
"""Scene entity names of the objects (filter order of every tactile sensor)."""
OBJECT_PRIMS = ("{ENV_REGEX_NS}/Cube", "{ENV_REGEX_NS}/Ball")
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
HANDS = (("right", "r"), ("left", "l"))
"""Arm index 0 is the right arm, 1 the left arm."""


@dataclass(frozen=True)
class TactileSensorSpec:
    name: str
    arm: int
    hand: str
    finger: str
    link: str
    body: str


def _specs() -> tuple[TactileSensorSpec, ...]:
    out = []
    for arm, (hand, p) in enumerate(HANDS):
        for finger in FINGERS:
            out.append(
                TactileSensorSpec(
                    f"tactile_{p}_{finger}_pad", arm, hand, finger, "pad", f"{p}_{finger}_tip_sensor_frame"
                )
            )
            out.append(
                TactileSensorSpec(f"tactile_{p}_{finger}_distal", arm, hand, finger, "distal", f"{p}_{finger}_distal")
            )
        out.append(TactileSensorSpec(f"tactile_{p}_index_finger_middle", arm, hand, "index_finger", "middle",
                                     f"{p}_index_finger_middle"))  # fmt: skip
    return tuple(out)


TACTILE_SENSORS = _specs()
"""All tactile sensors, right hand first; the order of every tactile tensor."""


def tactile_sensor_cfgs() -> dict[str, ContactSensorCfg]:
    """Contact sensor configurations of all tactile links (add them to the scene)."""
    return {
        s.name: ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/wuji_{s.hand}_hand/{s.body}",
            filter_prim_paths_expr=list(OBJECT_PRIMS),
            track_contact_points=True,
            max_contact_data_count_per_prim=16,
        )
        for s in TACTILE_SENSORS
    }


@dataclass
class FingertipFrame:
    """Tactile readings of all sensors, environment frame (N environments, S sensors)."""

    contact: torch.Tensor
    """(N, S) bool: touching an object, with a valid contact location."""
    points: torch.Tensor
    """(N, S, 3) contact locations (zeros where there is no contact)."""
    normals: torch.Tensor
    """(N, S, 3) outward surface normals at the contacts."""
    forces: torch.Tensor
    """(N, S) normal force from the objects [N]."""
    net_forces: torch.Tensor
    """(N, S) normal force from anything, the table included [N]."""
    body_pos: torch.Tensor
    """(N, S, 3) position of each sensing link."""
    body_quat: torch.Tensor
    """(N, S, 4) orientation of each sensing link, (x, y, z, w)."""
    gt_object: torch.Tensor
    """(N, S) index into OBJECT_NAMES of the touched object, -1 for none (evaluation only)."""


def _cache(env: ManagerBasedEnv) -> dict:
    cache = getattr(env, "_tactile_mapping_cache", None)
    if cache is None:
        robot = env.scene["robot"]
        body_ids, _ = robot.find_bodies([s.body for s in TACTILE_SENSORS], preserve_order=True)
        tip_ids, _ = robot.find_bodies([L.FINGERTIP_BODY["right"], L.FINGERTIP_BODY["left"]], preserve_order=True)
        cache = {"body_ids": body_ids, "tip_ids": tip_ids}
        env._tactile_mapping_cache = cache
    return cache


def read_fingertips(env: ManagerBasedEnv, min_force: float = 1e-4) -> FingertipFrame:
    """Read every tactile sensor (see module doc)."""
    cache = _cache(env)
    origins = env.scene.env_origins[:, None, :]
    robot = env.scene["robot"].data
    body_pos = robot.body_pos_w.torch[:, cache["body_ids"]] - origins
    body_quat = robot.body_quat_w.torch[:, cache["body_ids"]]
    forces, points, normals, nets, objs = [], [], [], [], []
    for spec in TACTILE_SENSORS:
        data = env.scene.sensors[spec.name].data
        f_obj = data.normal_force_matrix_w.torch[:, 0]  # (N, K, 3) force on the link from each object
        p_obj = data.contact_pos_w.torch[:, 0]  # (N, K, 3) mean contact point with each object (NaN: none)
        mag = f_obj.norm(dim=-1)
        f, k = mag.max(dim=-1)
        idx = k[:, None, None].expand(-1, 1, 3)
        forces.append(f)
        objs.append(k)
        points.append(p_obj.gather(1, idx)[:, 0])
        normals.append(f_obj.gather(1, idx)[:, 0])
        nets.append(data.net_normal_forces_w.torch[:, 0].norm(dim=-1))
    forces = torch.stack(forces, dim=1)
    points = torch.stack(points, dim=1) - origins
    normals = torch.stack(normals, dim=1)
    normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    # orient outward (object -> finger), independent of the sign convention of the reported force
    side = ((body_pos - points) * normals).sum(dim=-1)
    normals = normals * torch.where(side < 0.0, -1.0, 1.0)[..., None]
    contact = torch.isfinite(points).all(dim=-1) & (forces > min_force)
    points = torch.where(contact[..., None], points, torch.zeros_like(points))
    normals = torch.where(contact[..., None], normals, torch.zeros_like(normals))
    gt = torch.where(contact, torch.stack(objs, dim=1), torch.full_like(forces, -1, dtype=torch.long))
    return FingertipFrame(contact, points, normals, torch.where(contact, forces, 0.0), torch.stack(nets, dim=1),
                          body_pos, body_quat, gt)  # fmt: skip


def index_fingertips(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Probing point (N, 2, 3) and finger direction (N, 2, 3) of the right and the left index finger, env frame."""
    cache = _cache(env)
    robot = env.scene["robot"].data
    pos = robot.body_pos_w.torch[:, cache["tip_ids"]]
    quat = robot.body_quat_w.torch[:, cache["tip_ids"]]
    offset = torch.tensor(L.TCP_OFFSET, device=env.device).expand_as(pos)
    axis = torch.tensor(L.FINGER_AXIS, device=env.device).expand_as(pos)
    return pos + quat_apply(quat, offset) - env.scene.env_origins[:, None, :], quat_apply(quat, axis)


def object_poses(env: ManagerBasedEnv) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """True object poses, env frame: name -> (position (N, 3), quaternion (N, 4) xyzw). Evaluation only."""
    out = {}
    for name in OBJECT_NAMES:
        data = env.scene[name].data
        out[name] = (data.root_pos_w.torch - env.scene.env_origins, data.root_quat_w.torch)
    return out
