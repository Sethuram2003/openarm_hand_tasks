# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Viewer markers of the in-hand exploration (Kit and the other Isaac Lab viewers).

* contacts: dots where the fingertips touched, drawn on the real object and moving with it (orange: the holding right
  hand, cyan: the feeling left hand);
* the reconstructed surface (the GPIS zero level set), floating ``display_offset`` beside the real object and turning
  with it, its points coloured by how sure the model is: green known to within 2 mm, yellow within 5 mm, red not yet.

The separate live window (Rerun) shows the same model with more detail; these markers only put it next to the robot.
"""

from __future__ import annotations

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


def _material(rgb):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)


class InHandMarkers:
    """Draws one environment's model (see module doc)."""

    def __init__(self, env_origins: np.ndarray, display_offset=(0.0, 0.0, 0.16), max_surface_points: int = 1500):
        self.origins = np.asarray(env_origins, dtype=float)
        self.offset = np.asarray(display_offset, dtype=float)
        self.max_surface_points = max_surface_points
        root = "/Visuals/TactileInHand"
        self.contacts = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/contacts", markers={
            "right": sim_utils.SphereCfg(radius=0.0025, visual_material=_material((1.0, 0.45, 0.05))),
            "left": sim_utils.SphereCfg(radius=0.0025, visual_material=_material((0.05, 0.75, 1.0))),
        }))  # fmt: skip
        self.surface = VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"{root}/surface", markers={
            "known": sim_utils.SphereCfg(radius=0.0015, visual_material=_material((0.1, 0.85, 0.25))),
            "unsure": sim_utils.SphereCfg(radius=0.0015, visual_material=_material((1.0, 0.85, 0.1))),
            "unknown": sim_utils.SphereCfg(radius=0.0015, visual_material=_material((0.95, 0.15, 0.1))),
        }))  # fmt: skip
        self._pick: np.ndarray | None = None

    @staticmethod
    def _show(markers: VisualizationMarkers, points: np.ndarray, indices: np.ndarray) -> None:
        if len(points) == 0:
            markers.set_visibility(False)
            return
        markers.set_visibility(True)
        markers.visualize(translations=np.asarray(points, dtype=np.float32),
                          marker_indices=np.asarray(indices, dtype=np.int32))  # fmt: skip

    def draw(self, env_id: int, contacts_w: np.ndarray, hands: np.ndarray, surface_w: np.ndarray,
             surface_std: np.ndarray) -> None:  # fmt: skip
        """Contacts (M, 3) with their hand (0 right, 1 left) and surface points (S, 3) with their std, env frame."""
        origin = self.origins[env_id]
        P = np.asarray(contacts_w, dtype=float).reshape(-1, 3)
        both = np.concatenate([P, P + self.offset]) + origin if len(P) else P
        self._show(self.contacts, both, np.concatenate([hands, hands]) if len(P) else np.zeros(0))
        S = np.asarray(surface_w, dtype=float).reshape(-1, 3)
        std = np.asarray(surface_std, dtype=float).reshape(-1)
        if len(S) > self.max_surface_points:
            if self._pick is None or len(self._pick) != self.max_surface_points or self._pick.max() >= len(S):
                self._pick = np.random.default_rng(0).choice(len(S), self.max_surface_points, replace=False)
            S, std = S[self._pick], std[self._pick]
        level = np.where(std < 0.002, 0, np.where(std < 0.005, 1, 2))
        self._show(self.surface, S + self.offset + origin if len(S) else S, level)
