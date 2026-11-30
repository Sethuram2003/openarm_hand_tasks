# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tactile mapping skill on the Isaac Lab environment: sensing -> exploration agents -> actions -> map.

Per environment there is one tactile map and one exploration agent per arm (right: the cube's region, left: the
ball's). Every control step :meth:`TactileMappingSkill.sense` reads the fingertip sensors and the index fingertip
poses (forward kinematics, as on the real robot), :meth:`act` passes the readings through the tactile sensor model
(sensor-frame contact location with noise) to the agents and turns their fingertip targets into actions, and
:meth:`after_step` updates the live view. The agents and the map never see the true object poses; those are only
used by :meth:`finish` to score the result.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from openarm_hand_tasks.tactile import (
    ApproachCone,
    ExplorationAgent,
    ExplorerConfig,
    GPISConfig,
    HandReading,
    MapConfig,
    TactileMap,
    TactileNoise,
    TactileSensorModel,
)

from . import layout as L
from .mdp.tactile import OBJECT_NAMES, TACTILE_SENSORS, index_fingertips, object_poses, read_fingertips

ARM_TERMS = ("right_arm", "left_arm")
TOUCH_THRESHOLD = 0.03
"""N: total normal force on a sensing link that counts as touching something (stops a guarded move)."""


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from quaternions (..., 4) in (x, y, z, w)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)  # fmt: skip


class TactileMappingSkill:
    """Runs the exploration on a ``ManagerBasedRLEnv`` of the tactile mapping task (see module doc)."""

    def __init__(
        self,
        env,
        strategy: str = "active",
        max_probes: int = 40,
        noise: TactileNoise | None = None,
        track_motion: bool = False,
        map_device: str = "cpu",
        seed: int = 0,
        markers: bool = True,
        display_offset=(0.0, 0.0, 0.20),
        max_vis_envs: int = 4,
        verbose: bool = True,
    ):
        self.env = env
        self.num_envs = env.num_envs
        self.strategy, self.max_probes, self.track_motion = strategy, max_probes, track_motion
        self.noise = noise if noise is not None else TactileNoise()
        self.map_device, self.seed, self.verbose = map_device, seed, verbose
        self.dt = env.step_dt
        self.t = 0.0
        am = env.action_manager
        self.slices, start = {}, 0
        for name, dim in zip(am.active_terms, am.action_term_dim, strict=True):
            self.slices[name] = slice(start, start + dim)
            start += dim
        self.action_dim = start
        for name in ARM_TERMS:
            if name not in self.slices:
                raise ValueError(f"The environment has no '{name}' action term; is this a tactile mapping task?")
        self.arm_sensors = [np.array([k for k, s in enumerate(TACTILE_SENSORS) if s.arm == arm]) for arm in (0, 1)]
        self.maps: dict[int, TactileMap] = {}
        self.agents: dict[int, list[ExplorationAgent]] = {}
        self.sensor_models: dict[int, TactileSensorModel] = {}
        self.episode = np.zeros(self.num_envs, dtype=int)
        self.t_start = np.zeros(self.num_envs)
        self.finished_at = np.full(self.num_envs, np.nan)
        self.results: list[dict] = []
        for e in range(self.num_envs):
            self._new_episode(e)
        self.vis = None
        self.vis_envs = list(range(min(self.num_envs, max_vis_envs)))
        if markers:
            from .visualization import TactileMapVisualizer

            self.vis = TactileMapVisualizer(env.scene.env_origins.cpu().numpy(), display_offset)
        self._last_mesh = dict.fromkeys(range(self.num_envs), -1e9)
        self._last_print = -1e9
        self._last_targets: dict[int, list[np.ndarray]] = {}
        self.wall_start = time.time()

    # ------------------------------------------------------------------------------------------------------

    def _new_episode(self, e: int) -> None:
        cfg = MapConfig(table_z=L.TABLE_TOP_Z, track_motion=self.track_motion, gpis=GPISConfig(device=self.map_device))
        tmap = TactileMap(cfg)
        cone = ApproachCone(*L.APPROACH_ELEVATION_DEG, *L.APPROACH_AZIMUTH_DEG)
        agents = []
        for arm, (name, region) in enumerate((("right", L.CUBE_REGION), ("left", L.BALL_REGION))):
            ecfg = ExplorerConfig(region_center=region, region_half=L.SEARCH_HALF, table_z=L.TABLE_TOP_Z, cone=cone,
                                  strategy=self.strategy, max_probes=self.max_probes,
                                  seed=self.seed + 101 * e + 7 * int(self.episode[e]))  # fmt: skip
            agents.append(ExplorationAgent(ecfg, tmap, arm=arm, name=name))
        self.maps[e], self.agents[e] = tmap, agents
        noise = TactileNoise(**{**self.noise.__dict__, "seed": self.noise.seed + 1000 * e + int(self.episode[e])})
        self.sensor_models[e] = TactileSensorModel(noise)
        self.t_start[e] = self.t
        self.finished_at[e] = np.nan

    @property
    def finished(self) -> bool:
        """Every environment has finished its exploration (and had a second to settle)."""
        return bool(np.all(np.isfinite(self.finished_at) & (self.t - self.finished_at > 1.0)))

    # ------------------------------------------------------------------------------------------------------

    def sense(self) -> dict[str, np.ndarray]:
        """Read touch and proprioception (call inside ``torch.inference_mode()``); numpy arrays."""
        frame = read_fingertips(self.env)
        tcp, axis = index_fingertips(self.env)
        robot = self.env.scene["robot"].data
        out = {
            "contact": frame.contact, "points": frame.points, "normals": frame.normals, "forces": frame.forces,
            "net": frame.net_forces, "body_pos": frame.body_pos, "body_quat": frame.body_quat, "gt": frame.gt_object,
            "tcp": tcp, "axis": axis, "root_pos": robot.root_pos_w.torch - self.env.scene.env_origins,
            "root_quat": robot.root_quat_w.torch,
        }  # fmt: skip
        return {k: v.detach().cpu().numpy() for k, v in out.items()}

    def _reading(self, e: int, arm: int, s: dict[str, np.ndarray]) -> HandReading:
        idx = self.arm_sensors[arm]
        contact = s["contact"][e, idx]
        reading = HandReading(
            contact=contact.copy(), points=s["points"][e, idx].copy(), normals=s["normals"][e, idx].copy(),
            forces=s["forces"][e, idx].copy(), touching=bool(np.any(s["net"][e, idx] > TOUCH_THRESHOLD)),
            sensor_ids=idx.copy(), gt=s["gt"][e, idx].copy(),
        )  # fmt: skip
        if contact.any():
            rot = quat_xyzw_to_matrix(s["body_quat"][e, idx])
            p, n, f, valid = self.sensor_models[e].read(reading.points, reading.normals, reading.forces,
                                                        s["body_pos"][e, idx], rot)  # fmt: skip
            reading.points, reading.normals, reading.forces = p, n, f
            reading.contact = contact & valid
        return reading

    def act(self, s: dict[str, np.ndarray]) -> torch.Tensor:
        """Actions for all environments: fingertip targets (robot base frame); zero hand offsets (pointing hands)."""
        actions = np.zeros((self.num_envs, self.action_dim), dtype=np.float32)
        for e in range(self.num_envs):
            R = quat_xyzw_to_matrix(s["root_quat"][e])
            targets = []
            for arm, term in enumerate(ARM_TERMS):
                agent = self.agents[e][arm]
                p, a = agent.step(
                    self.t - self.t_start[e], s["tcp"][e, arm], s["axis"][e, arm], self._reading(e, arm, s)
                )
                targets.append(p)
                actions[e, self.slices[term]] = np.concatenate([R.T @ (p - s["root_pos"][e]), R.T @ a])
            self._last_targets[e] = targets
            if np.isnan(self.finished_at[e]) and all(a.done for a in self.agents[e]):
                self.finished_at[e] = self.t
                self._report(e, "finished")
        return torch.from_numpy(actions).to(self.env.device)

    def after_step(self, resets: np.ndarray | None = None) -> None:
        """Advance time, restart environments that were reset, refresh the view and the console."""
        self.t += self.dt
        if resets is not None:
            for e in np.nonzero(resets)[0]:
                if np.isnan(self.finished_at[e]):
                    self._report(int(e), "reset before the exploration finished")
                self.episode[e] += 1
                self._new_episode(int(e))
        if self.vis is not None:
            for e in self.vis_envs:
                if self.t - self._last_mesh[e] > 1.0:
                    self.vis.update_surfaces(e, self.maps[e])
                    self._last_mesh[e] = self.t
            if int(round(self.t / self.dt)) % 5 == 0:
                self.vis.draw(
                    {e: self.maps[e] for e in self.vis_envs}, {e: self._last_targets.get(e, []) for e in self.vis_envs}
                )
        if self.verbose and self.t - self._last_print >= 3.0:
            self._last_print = self.t
            self._print_progress()

    # ------------------------------------------------------------------------------------------------------

    def _print_progress(self) -> None:
        e = 0
        parts = [f"[{self.t:7.1f}s sim, {time.time() - self.wall_start:6.0f}s wall]"]
        for agent in self.agents[e]:
            parts.append(f"{agent.name}: {agent.status} ({agent.n_contacts} contacts)")
        for obj in self.maps[e].objects:
            if obj.num_contacts and obj.shape is not None:
                parts.append(f"object {obj.id}: {obj.shape.describe()}")
        print(" | ".join(parts), flush=True)

    def ground_truth(self, e: int) -> list[dict]:
        """True objects of environment ``e`` (for scoring only)."""
        with torch.inference_mode():
            poses = {k: (p[e].cpu().numpy(), q[e].cpu().numpy()) for k, (p, q) in object_poses(self.env).items()}
        out = []
        for name in OBJECT_NAMES:
            pos, q = poses[name]
            x, y, z, w = q
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            if name == "cube":
                out.append(
                    {"name": "cube", "kind": "box", "center": pos.tolist(), "size": [L.CUBE_SIZE] * 3, "yaw": yaw}
                )
            else:
                out.append(
                    {"name": "ball", "kind": "sphere", "center": pos.tolist(), "radius": L.BALL_RADIUS, "yaw": 0.0}
                )
        return out

    def _report(self, e: int, why: str) -> None:
        self.results.append({"env": e, "episode": int(self.episode[e]), "why": why, "t": self.t,
                             "map": self.maps[e], "agents": self.agents[e], "gt": self.ground_truth(e)})  # fmt: skip

    def finish(self, out_dir: str) -> list[dict]:
        """Save every finished (or interrupted) map with its evaluation and print a summary."""
        for e in range(self.num_envs):
            if np.isnan(self.finished_at[e]):
                self._report(e, "stopped")
        summaries = []
        for res in self.results:
            e, k = res["env"], res["episode"]
            folder = os.path.join(out_dir, f"env{e}" + (f"_episode{k}" if k else ""))
            agents = res["agents"]
            arms = [
                {"name": a.name, "status": a.status, "probes": a.n_probes, "contacts": a.n_contacts} for a in agents
            ]
            report = res["map"].save(folder, ground_truth=res["gt"], extra={
                "why": res["why"], "sim_time_s": res["t"], "strategy": self.strategy, "max_probes": self.max_probes,
                "track_motion": self.track_motion, "noise": self.noise.__dict__, "ground_truth": res["gt"],
                "arms": arms,
            })  # fmt: skip
            with open(os.path.join(folder, "probes.json"), "w") as f:
                json.dump({a.name: a.log for a in agents}, f, indent=1, default=float)
            summaries.append(report)
            print(f"\n=== env {e}{f' episode {k}' if k else ''} ({res['why']}, {res['t']:.0f} s): saved to {folder}")
            for a in agents:
                print(f"  {a.name:5s} arm: {a.n_probes} touches, {a.n_contacts} contacts - {a.status}")
            for obj in report["objects"]:
                shape = obj.get("shape")
                ev = obj.get("evaluation", {})
                desc = shape["description"] if shape else "not enough contacts to recognise"
                line = f"  object {obj['id']}: {desc} ({obj['num_contacts']} contacts)"
                if ev:
                    line += f"  -> true {ev['matched']}"
                    if "size_error_mm" in ev:
                        line += (
                            f", size error {ev['size_error_mm']:.1f} mm, centre error {ev['center_error_mm']:.1f} mm"
                        )
                    if "chamfer_mm" in ev:
                        line += f", surface error {ev['chamfer_mm']:.1f} mm"
                    line += f", touched {100 * ev['touched_fraction']:.0f}% of its surface"
                print(line)
        return summaries
