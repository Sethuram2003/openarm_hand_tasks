# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plain-text point cloud and mesh writers (no dependencies): open the files in MeshLab, Blender or Isaac Sim."""

from __future__ import annotations

import numpy as np


def write_ply(
    path: str, points: np.ndarray, normals: np.ndarray | None = None, colors: np.ndarray | None = None
) -> None:
    """ASCII PLY point cloud; ``colors`` are 0-255 RGB."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    cols = [points]
    header = ["ply", "format ascii 1.0", f"element vertex {len(points)}", "property float x", "property float y",
              "property float z"]  # fmt: skip
    if normals is not None:
        cols.append(np.asarray(normals, dtype=float).reshape(-1, 3))
        header += ["property float nx", "property float ny", "property float nz"]
    if colors is not None:
        cols.append(np.asarray(colors, dtype=float).reshape(-1, 3))
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    data = np.hstack(cols)
    n_float = data.shape[1] - (3 if colors is not None else 0)
    with open(path, "w") as f:
        f.write("\n".join(header) + "\n")
        for row in data:
            vals = [f"{v:.6f}" for v in row[:n_float]] + [str(int(v)) for v in row[n_float:]]
            f.write(" ".join(vals) + "\n")


def write_obj(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    """Wavefront OBJ triangle mesh."""
    with open(path, "w") as f:
        for v in np.asarray(verts, dtype=float).reshape(-1, 3):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in np.asarray(faces, dtype=int).reshape(-1, 3) + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")
