# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Live view of the tactile map with Isaac Lab visualization markers (Kit, Newton, Rerun and Viser viewers).

* contacts: small dots where the fingertips touched (orange: right hand, cyan: left hand), on the real objects
  and again on the floating model;
* the reconstructed surface (the GPIS zero level set), floating ``display_offset`` above the real object, its points
  coloured by how sure the map is: green known to within 2 mm, yellow within 5 mm, red still unknown;
* the recognised shape (a translucent box, ball or cylinder of the estimated size) around the floating surface;
* where each fingertip is being sent (magenta).
"""

from __future__ import annotations

import math

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

from openarm_hand_tasks.tactile import TactileMap


def _material(rgb, opacity: float = 1.0):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, opacity=opacity)


class TactileMapVisualizer:
    """Draws the maps of some environments (see module doc)."""

    def __init__(self, env_origins: np.ndarray, display_offset=(0.0, 0.0, 0.20), max_surface_points: int = 1500):
        self.origins = np.asarray(env_origins, dtype=float)
        self.offset = np.asarray(display_offset, dtype=float)
        self.max_surface_points = max_surface_points
        root = "/Visuals/TactileMap"
        self.contacts = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/contacts", markers={
            "right": sim_utils.SphereCfg(radius=0.0028, visual_material=_material((1.0, 0.45, 0.05))),
            "left": sim_utils.SphereCfg(radius=0.0028, visual_material=_material((0.05, 0.75, 1.0))),
        }))  # fmt: skip
        self.surface = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/surface", markers={
            "known": sim_utils.SphereCfg(radius=0.0016, visual_material=_material((0.1, 0.85, 0.25))),
            "unsure": sim_utils.SphereCfg(radius=0.0016, visual_material=_material((1.0, 0.85, 0.1))),
            "unknown": sim_utils.SphereCfg(radius=0.0016, visual_material=_material((0.95, 0.15, 0.1))),
        }))  # fmt: skip
        self.shapes = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/shapes", markers={
            "box": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=_material((0.3, 0.6, 1.0), 0.25)),
            "sphere": sim_utils.SphereCfg(radius=0.5, visual_material=_material((0.3, 0.6, 1.0), 0.25)),
            "cylinder": sim_utils.CylinderCfg(radius=0.5, height=1.0, visual_material=_material((0.3, 0.6, 1.0), 0.25)),
        }))  # fmt: skip
        self.targets = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/targets", markers={
            "target": sim_utils.SphereCfg(radius=0.004, visual_material=_material((0.9, 0.1, 0.9))),
        }))  # fmt: skip
        self._surface_cache: dict[tuple[int, int], tuple[int, np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _show(
        markers: VisualizationMarkers,
        translations: list,
        indices: list | None = None,
        scales: list | None = None,
        orientations: list | None = None,
    ) -> None:
        if not translations:
            markers.set_visibility(False)
            return
        markers.set_visibility(True)
        kwargs = {"translations": np.asarray(translations, dtype=np.float32)}
        if indices is not None:
            kwargs["marker_indices"] = np.asarray(indices, dtype=np.int32)
        if scales is not None:
            kwargs["scales"] = np.asarray(scales, dtype=np.float32)
        if orientations is not None:
            kwargs["orientations"] = np.asarray(orientations, dtype=np.float32)
        markers.visualize(**kwargs)

    def update_surfaces(self, env_id: int, tmap: TactileMap) -> None:
        """Re-extract the floating surfaces of one map (expensive: call when the map changed, about once a second)."""
        for obj in tmap.objects:
            if obj.gpis is None or not obj.num_contacts:
                continue
            key = (env_id, obj.id)
            if key in self._surface_cache and self._surface_cache[key][0] == obj.version:
                continue
            verts, _, std = obj.mesh(resolution=0.003)
            if len(verts) > self.max_surface_points:
                pick = np.random.default_rng(obj.version).choice(len(verts), self.max_surface_points, replace=False)
                verts, std = verts[pick], std[pick]
            self._surface_cache[key] = (obj.version, verts, std)

    def draw(self, maps: dict[int, TactileMap], targets: dict[int, list[np.ndarray]] | None = None) -> None:
        """Draw the maps (env id -> map) and fingertip targets (env id -> one environment-frame point per arm)."""
        c_pts, c_idx, s_pts, s_idx, g_pts, g_idx, g_scale, g_rot, t_pts = [], [], [], [], [], [], [], [], []
        for env_id, tmap in maps.items():
            origin = self.origins[env_id]
            for obj in tmap.objects:
                if not obj.num_contacts:
                    continue
                P = obj.points_env() + origin
                arms = np.asarray(obj.arms)
                for p, a in zip(P, arms, strict=True):
                    c_pts += [p, p + self.offset]
                    c_idx += [0 if a <= 0 else 1] * 2
                cached = self._surface_cache.get((env_id, obj.id))
                if cached is not None:
                    _, verts, std = cached
                    s_pts += list(verts + origin + self.offset)
                    s_idx += list(np.where(std < 0.002, 0, np.where(std < 0.005, 1, 2)))
                shape = obj.shape
                if shape is not None:
                    g_pts.append(obj.to_env(shape.center) + origin + self.offset)
                    yaw = shape.yaw + obj.pose[2]
                    g_rot.append([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)])
                    g_idx.append({"box": 0, "sphere": 1, "cylinder": 2}[shape.kind])
                    g_scale.append(shape.size)
            if targets is not None:
                t_pts += [np.asarray(p) + origin for p in targets.get(env_id, [])]
        self._show(self.contacts, c_pts, c_idx)
        self._show(self.surface, s_pts, s_idx)
        self._show(self.shapes, g_pts, g_idx, g_scale, g_rot)
        self._show(self.targets, t_pts)
