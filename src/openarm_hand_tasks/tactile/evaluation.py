# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare a tactile reconstruction with the true object (simulation only: the robot never sees these numbers).

Metrics (millimetres unless stated):

* ``recognised``: the recognised primitive kind equals the true one (box / sphere).
* ``size_error_mm``: box - mean absolute error of the three extents; sphere - radius error.
* ``center_error_mm``: distance between the estimated and the true centre.
* ``contact_error_mm``: mean distance of the contacts to the true surface (sensor + kinematics accuracy).
* ``surface_accuracy_mm``: mean distance from the reconstructed (GPIS) surface to the true surface.
* ``surface_completeness_mm``: mean distance from the true surface to the reconstructed one (the bottom face, which
  rests on the table and cannot be touched, is excluded).
* ``chamfer_mm``: mean of accuracy and completeness.
* ``touched_fraction``: share of the true (touchable) surface within 5 mm of a contact.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from .shapes import sdf_box_rot, sdf_sphere
from .surface import box_mesh, sample_mesh, sphere_mesh

if TYPE_CHECKING:
    from .mapper import ObjectModel


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def gt_axes(gt: dict) -> np.ndarray:
    """Axes (columns) of a true object: from ``quat`` (x, y, z, w) when given, else from ``yaw``."""
    if "quat" in gt:
        return quat_xyzw_to_matrix(gt["quat"])
    c, s = math.cos(float(gt.get("yaw", 0.0))), math.sin(float(gt.get("yaw", 0.0)))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _gt_sdf(gt: dict, x: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64)
    c = torch.as_tensor(np.asarray(gt["center"], dtype=float), dtype=torch.float64)
    if gt["kind"] == "sphere":
        return sdf_sphere(xt, c, torch.tensor(float(gt["radius"]), dtype=torch.float64)).numpy()
    half = torch.as_tensor(np.asarray(gt["size"], dtype=float) / 2.0, dtype=torch.float64)
    return sdf_box_rot(xt, c, half, torch.as_tensor(gt_axes(gt), dtype=torch.float64)).numpy()


def _gt_surface_samples(gt: dict, n: int, table_z: float | None) -> np.ndarray:
    if gt["kind"] == "sphere":
        v, f = sphere_mesh(gt["center"], float(gt["radius"]), subdivisions=3)
    else:
        v, f = box_mesh(np.zeros(3), np.asarray(gt["size"], dtype=float) / 2.0, 0.0)
        v = v @ gt_axes(gt).T + np.asarray(gt["center"], dtype=float)
    pts = sample_mesh(v, f, n, seed=1)
    if table_z is not None:
        pts = pts[pts[:, 2] > table_z + 0.002]
    return pts


def nearest_distances(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """For each point of ``a``, the distance to the nearest point of ``b``."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        d = np.linalg.norm(a[s : s + chunk, None, :] - b[None, :, :], axis=-1)
        out[s : s + chunk] = d.min(axis=1)
    return out


def match_ground_truth(center: np.ndarray, ground_truth: list[dict]) -> dict:
    return min(ground_truth, key=lambda g: float(np.linalg.norm(np.asarray(g["center"]) - center)))


def evaluate_object(obj: ObjectModel, ground_truth: list[dict]) -> dict:
    """Metrics of one map object against the nearest true object."""
    obj.fit()
    gt = match_ground_truth(obj.center_estimate(), ground_truth)
    table_z = obj.cfg.table_z
    out: dict = {"matched": gt.get("name", gt["kind"])}
    P = obj.points_env()
    out["contact_error_mm"] = float(np.mean(np.abs(_gt_sdf(gt, P))) * 1000) if len(P) else float("nan")
    gt_pts = _gt_surface_samples(gt, 6000, table_z)
    out["touched_fraction"] = float(np.mean(nearest_distances(gt_pts, P) < 0.005)) if len(P) else 0.0
    shape = obj.shape
    if shape is not None:
        out["recognised_as"] = shape.label
        out["recognised"] = shape.kind == gt["kind"]
        center_env = obj.to_env(shape.center)
        out["center_error_mm"] = float(np.linalg.norm(center_env - np.asarray(gt["center"])) * 1000)
        if gt["kind"] == "sphere":
            est_r = shape.radius if shape.radius is not None else float(np.mean(shape.size) / 2)
            out["size_error_mm"] = float(abs(est_r - gt["radius"]) * 1000)
            out["estimated_radius_mm"] = est_r * 1000
        else:
            est = np.sort(shape.size)
            true = np.sort(np.asarray(gt["size"], dtype=float))
            out["size_error_mm"] = float(np.mean(np.abs(est - true)) * 1000)
            out["estimated_size_mm"] = [float(v * 1000) for v in shape.size]
            if shape.kind == "box" and shape.rotation is None and "quat" not in gt:
                dyaw = (shape.yaw + obj.pose[2] - float(gt.get("yaw", 0.0)) + math.pi / 4) % (math.pi / 2) - math.pi / 4
                out["yaw_error_deg"] = abs(math.degrees(dyaw))
            elif shape.kind == "box":
                # each true face axis against the nearest estimated one (a box is symmetric under axis swaps)
                est_axes = obj.dir_to_env(shape.axes.T).T
                cosines = np.abs(gt_axes(gt).T @ est_axes).max(axis=1)
                out["axis_error_deg"] = float(np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0))).mean())
    verts, faces, _ = obj.mesh()
    if len(faces):
        rec = sample_mesh(verts, faces, 6000, seed=2)
        if table_z is not None:
            rec = rec[rec[:, 2] > table_z + 0.002]
        acc = float(np.mean(np.abs(_gt_sdf(gt, rec))) * 1000)
        comp = float(np.mean(nearest_distances(gt_pts, rec)) * 1000)
        out.update(surface_accuracy_mm=acc, surface_completeness_mm=comp, chamfer_mm=0.5 * (acc + comp))
    return out
