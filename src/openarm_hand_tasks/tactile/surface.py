# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Surface extraction and simple meshes (numpy only).

:func:`marching_tetrahedra` turns a sampled implicit function (the GPIS mean) into a closed triangle mesh. It
splits every grid cell into six tetrahedra along its main diagonal (Kuhn triangulation), so it needs no 256-case
lookup table and produces watertight, consistently oriented meshes (outward normals).
"""

from __future__ import annotations

import math

import numpy as np

# corner index of a grid cell: x + 2 y + 4 z; six tetrahedra sharing the diagonal 0-7
_TETS = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])
_CORNERS = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)])


def _case_table() -> list[list[list[tuple[int, int]]]]:
    """Triangles (as triples of tetrahedron edges) for each of the 16 inside/outside patterns."""
    table = []
    for code in range(16):
        inside = [k for k in range(4) if (code >> k) & 1]
        outside = [k for k in range(4) if not (code >> k) & 1]
        tris: list[list[tuple[int, int]]] = []
        if len(inside) in (1, 3):
            lone = inside[0] if len(inside) == 1 else outside[0]
            others = [k for k in range(4) if k != lone]
            tris.append([(lone, others[0]), (lone, others[1]), (lone, others[2])])
        elif len(inside) == 2:
            i, j = inside
            k, m = outside
            tris.append([(i, k), (i, m), (j, m)])
            tris.append([(i, k), (j, m), (j, k)])
        table.append(tris)
    return table


_TABLE = _case_table()


def marching_tetrahedra(
    values: np.ndarray, origin: np.ndarray, spacing: np.ndarray, level: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh of the level set ``values == level`` (inside where values < level).

    Args:
        values: Function samples on a regular grid, (nx, ny, nz), ``values[i, j, k]`` at ``origin + spacing * ijk``.
        origin: Position of sample (0, 0, 0), (3,).
        spacing: Grid spacing along x, y, z, (3,).
        level: Iso-level.

    Returns:
        Vertices (V, 3) and triangles (F, 3), oriented with outward (towards larger values) normals.
    """
    v = np.asarray(values, dtype=float) - level
    nx, ny, nz = v.shape
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float) * np.ones(3)
    ii, jj, kk = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), np.arange(nz - 1), indexing="ij")
    base = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    corners = base[:, None, :] + _CORNERS[None, :, :]  # (C, 8, 3)
    corner_lin = (corners[..., 0] * ny + corners[..., 1]) * nz + corners[..., 2]  # (C, 8)
    flat = v.ravel()

    def position(lin: np.ndarray) -> np.ndarray:
        i = lin // (ny * nz)
        j = (lin // nz) % ny
        k = lin % nz
        return origin + spacing * np.stack([i, j, k], axis=-1)

    tri_a, tri_b, tri_out = [], [], []
    weights = np.array([1, 2, 4, 8])
    for tet in _TETS:
        g = corner_lin[:, tet]  # (C, 4)
        inside = flat[g] < 0.0
        code = (inside * weights).sum(axis=1)
        for c in range(1, 15):
            sel = np.nonzero(code == c)[0]
            if len(sel) == 0:
                continue
            gs = g[sel]
            ins = inside[sel]
            for tri in _TABLE[c]:
                tri_a.append(np.stack([gs[:, a] for a, _ in tri], axis=1))
                tri_b.append(np.stack([gs[:, b] for _, b in tri], axis=1))
                # outward reference: mean of outside vertices minus mean of inside vertices of this tetrahedron
                pos = position(gs)  # (S, 4, 3)
                w_out = (~ins)[..., None].astype(float)
                w_in = ins[..., None].astype(float)
                out_c = (pos * w_out).sum(1) / np.maximum(w_out.sum(1), 1)
                in_c = (pos * w_in).sum(1) / np.maximum(w_in.sum(1), 1)
                tri_out.append(out_c - in_c)
    if not tri_a:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    ea = np.concatenate(tri_a)  # (F, 3) global sample index of one end of each triangle-vertex edge
    eb = np.concatenate(tri_b)
    outward = np.concatenate(tri_out)
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    keys = lo.astype(np.int64) * (nx * ny * nz) + hi.astype(np.int64)
    uniq, inverse = np.unique(keys.ravel(), return_inverse=True)
    ua, ub = uniq // (nx * ny * nz), uniq % (nx * ny * nz)
    va, vb = flat[ua], flat[ub]
    t = va / np.where(np.abs(va - vb) < 1e-15, 1e-15, va - vb)
    pa, pb = position(ua), position(ub)
    verts = pa + np.clip(t, 0.0, 1.0)[:, None] * (pb - pa)
    faces = inverse.reshape(-1, 3)
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    flip = (np.cross(p1 - p0, p2 - p0) * outward).sum(axis=1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    # drop degenerate triangles (merged vertices, or zero area where a sample lies exactly on the level set)
    area2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    good &= area2 > 1e-14 * float(np.prod(spacing)) ** (2.0 / 3.0)
    return verts, faces[good]


def sample_mesh(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Points sampled uniformly on a triangle mesh (area weighted), (n, 3)."""
    if len(faces) == 0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    u, w = rng.random(n), rng.random(n)
    flip = u + w > 1.0
    u[flip], w[flip] = 1.0 - u[flip], 1.0 - w[flip]
    return p0[idx] + u[:, None] * (p1[idx] - p0[idx]) + w[:, None] * (p2[idx] - p0[idx])


def box_mesh(center: np.ndarray, half: np.ndarray, yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed box mesh, vertical axis, turned by ``yaw``."""
    signs = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float)
    local = signs * np.asarray(half, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    verts = local @ R.T + np.asarray(center, dtype=float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    faces = []
    for a, b, cc, d in quads:
        faces += [(a, b, cc), (a, cc, d)]
    return verts, np.array(faces, dtype=int)


def sphere_mesh(center: np.ndarray, radius: float, subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Icosphere mesh."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]  # fmt: skip
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]  # fmt: skip
    V = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]
    F = faces

    def mid(a: int, b: int, cache: dict[tuple[int, int], int]) -> int:
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = V[a] + V[b]
            V.append(m / np.linalg.norm(m))
            cache[key] = len(V) - 1
        return cache[key]

    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}
        newF = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b, cache), mid(b, c, cache), mid(c, a, cache)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = newF
    return np.array(V) * radius + np.asarray(center, dtype=float), np.array(F, dtype=int)


def cylinder_mesh(
    center: np.ndarray, radius: float, half_height: float, sides: int = 48
) -> tuple[np.ndarray, np.ndarray]:
    """Closed vertical cylinder mesh."""
    center = np.asarray(center, dtype=float)
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], axis=1) * radius
    bottom = np.c_[ring, np.full(sides, -half_height)] + center
    top = np.c_[ring, np.full(sides, half_height)] + center
    verts = np.vstack([bottom, top, center + [0, 0, -half_height], center + [0, 0, half_height]])
    cb, ct = 2 * sides, 2 * sides + 1
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces += [(i, j, sides + j), (i, sides + j, sides + i), (cb, j, i), (ct, sides + i, sides + j)]
    return verts, np.array(faces, dtype=int)
