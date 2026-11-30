# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shape recognition from touch: fit primitives to the contacts and say what the object is.

Three object models are fitted to the contacts (and kept clear of the free space the fingertip passed through):

* sphere   (centre, radius)                                         4 parameters
* box      (vertical axis: centre x/y, yaw, half extents; resting on the table, so its bottom is the table)  6
* cylinder (vertical axis: centre x/y, radius, height; resting on the table)                                   4

and the model with the best trade-off between fit and complexity (a BIC-like score) is chosen. A box whose three
extents agree within 20 % is called a cube, a sphere a ball. Fitting uses torch autograd with L-BFGS on robust
(Huber) signed-distance residuals; initial guesses come from the contact normals (e.g. a sphere's centre is where
all normals point from, a box's yaw is the dominant direction of its side normals modulo 90 degrees).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .surface import box_mesh, cylinder_mesh, sphere_mesh

_DT = torch.float64


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=float), dtype=_DT)


def _norm(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((v * v).sum(-1) + 1e-14)


def sdf_sphere(x: torch.Tensor, center: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    return _norm(x - center) - radius


def sdf_box(x: torch.Tensor, center: torch.Tensor, half: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Signed distance to a box with a vertical axis turned by ``yaw``."""
    d = x - center
    c, s = torch.cos(yaw), torch.sin(yaw)
    local = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], dim=-1)
    q = local.abs() - half
    outside = _norm(q.clamp_min(0.0)) - 1e-7
    inside = q.max(dim=-1).values.clamp_max(0.0)
    return outside.clamp_min(0.0) + inside


def sdf_cylinder(
    x: torch.Tensor, center: torch.Tensor, radius: torch.Tensor, half_height: torch.Tensor
) -> torch.Tensor:
    """Signed distance to a vertical cylinder centred at ``center``."""
    d = x - center
    q = torch.stack([_norm(d[..., :2]) - radius, d[..., 2].abs() - half_height], dim=-1)
    outside = _norm(q.clamp_min(0.0)) - 1e-7
    inside = q.max(dim=-1).values.clamp_max(0.0)
    return outside.clamp_min(0.0) + inside


@dataclass
class ShapeEstimate:
    """A recognised object: primitive kind, a human label, pose and size (metres, radians)."""

    kind: str
    label: str
    center: np.ndarray
    size: np.ndarray
    """Full extents along the object's own x, y, z axes."""
    yaw: float = 0.0
    radius: float | None = None
    rms: float = float("nan")
    """RMS signed distance of the contacts to the fitted surface."""
    score: float = float("inf")
    n_points: int = 0
    candidates: dict[str, dict] = field(default_factory=dict)

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        c = _t(self.center).to(x.device)
        if self.kind == "sphere":
            return sdf_sphere(x, c, torch.tensor(self.radius, dtype=_DT, device=x.device))
        if self.kind == "box":
            return sdf_box(x, c, _t(self.size / 2.0).to(x.device), torch.tensor(self.yaw, dtype=_DT, device=x.device))
        return sdf_cylinder(
            x, c, torch.tensor(self.radius, dtype=_DT, device=x.device),
            torch.tensor(self.size[2] / 2.0, dtype=_DT, device=x.device),
        )  # fmt: skip

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "sphere":
            return sphere_mesh(self.center, float(self.radius))
        if self.kind == "box":
            return box_mesh(self.center, self.size / 2.0, self.yaw)
        return cylinder_mesh(self.center, float(self.radius), float(self.size[2] / 2.0))

    def describe(self) -> str:
        cm = self.size * 100.0
        if self.kind == "sphere":
            return f"{self.label}: diameter {2 * self.radius * 100:.1f} cm"
        if self.kind == "cylinder":
            return f"{self.label}: diameter {2 * self.radius * 100:.1f} cm, height {cm[2]:.1f} cm"
        return f"{self.label}: {cm[0]:.1f} x {cm[1]:.1f} x {cm[2]:.1f} cm, yaw {math.degrees(self.yaw):.0f} deg"

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "label": self.label,
            "center": [float(v) for v in self.center],
            "size": [float(v) for v in self.size],
            "yaw_deg": math.degrees(self.yaw),
            "radius": None if self.radius is None else float(self.radius),
            "rms_mm": self.rms * 1000.0,
            "n_points": self.n_points,
            "description": self.describe(),
            "candidates": self.candidates,
        }


# ------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------


def _huber(r: torch.Tensor, delta: float) -> torch.Tensor:
    a = r.abs()
    return torch.where(a < delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def _lbfgs(params: list[torch.Tensor], loss_fn, iters: int = 80) -> None:
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-14)  # fmt: skip

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    opt.step(closure)


def _circle_fit(xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Algebraic (Kåsa) circle fit."""
    if len(xy) < 3:
        return None
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy**2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r2 = sol[2] + c @ c
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return c, math.sqrt(r2)


def sphere_from_normals(points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Least-squares sphere through the contacts with the contact normals pointing away from its centre."""
    if len(points) < 3:
        return None
    m = len(points)
    A = np.zeros((3 * m, 4))
    A[:, :3] = np.tile(np.eye(3), (m, 1))
    A[:, 3] = normals.reshape(-1)
    sol, *_ = np.linalg.lstsq(A, points.reshape(-1), rcond=None)
    c, r = sol[:3], sol[3]
    if not np.isfinite(r) or r <= 0.002:
        return None
    return c, float(r)


# ------------------------------------------------------------------------------------------------------------
# fits
# ------------------------------------------------------------------------------------------------------------


def _fit_sphere(P, N, F, free_margin, delta):
    init = sphere_from_normals(P, N)
    if init is None or not (0.003 < init[1] < 0.3):
        return None
    c = _t(init[0]).clone().requires_grad_(True)
    lr = torch.tensor(math.log(init[1]), dtype=_DT, requires_grad=True)
    Pt, Ft = _t(P), _t(F) if len(F) else None

    def loss():
        d = sdf_sphere(Pt, c, lr.exp())
        val = _huber(d, delta).mean()
        if Ft is not None:
            val = val + 10.0 * (torch.relu(free_margin - sdf_sphere(Ft, c, lr.exp())) ** 2).mean()
        return val

    _lbfgs([c, lr], loss)
    r = float(lr.detach().exp())
    center = c.detach()
    return {"center": center.numpy(), "radius": r, "params": 4,
            "sdf": lambda x, c=center, r=r: sdf_sphere(x, c, torch.tensor(r, dtype=_DT))}  # fmt: skip


def _box_init(P, N, table_z, rest):
    side = np.abs(N[:, 2]) < 0.6
    if side.sum() >= 2:
        th = np.arctan2(N[side, 1], N[side, 0])
        yaw = 0.25 * math.atan2(np.sin(4 * th).sum(), np.cos(4 * th).sum())
    else:
        xy = P[:, :2] - P[:, :2].mean(0)
        _, vecs = np.linalg.eigh(xy.T @ xy)
        major = vecs[:, -1]
        yaw = math.atan2(major[1], major[0])
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s], [-s, c]])  # world -> box (horizontal)
    u = P[:, :2] @ R.T
    nl = N[:, :2] @ R.T
    top_pts = P[N[:, 2] > 0.75, 2]
    top = top_pts.mean() if len(top_pts) else P[:, 2].max()
    bottom = table_z if (rest and table_z is not None) else P[:, 2].min()
    hz = max(0.5 * (top - bottom), 0.004)
    # face positions along the box's horizontal axes (None: that face was never touched)
    faces = []
    for k in range(2):
        plus, minus = u[nl[:, k] > 0.75, k], u[nl[:, k] < -0.75, k]
        faces.append((plus.mean() if len(plus) else None, minus.mean() if len(minus) else None))
    # an extent that was never bracketed by two touched faces is assumed like one that was (or like the height):
    # "the unseen side is probably like the seen side"
    known = [0.5 * (p - m) for p, m in faces if p is not None and m is not None]
    guess = max(known) if known else hz
    center_l, half_l = np.zeros(2), np.zeros(2)
    for k, (p, m) in enumerate(faces):
        lo_all, hi_all = u[:, k].min(), u[:, k].max()
        if p is not None and m is not None:
            hi, lo = p, m
        elif p is not None:
            hi, lo = p, min(lo_all, p - 2.0 * guess)
        elif m is not None:
            lo, hi = m, max(hi_all, m + 2.0 * guess)
        else:
            mid, half = 0.5 * (lo_all + hi_all), max(0.5 * (hi_all - lo_all), guess)
            lo, hi = mid - half, mid + half
        center_l[k], half_l[k] = 0.5 * (hi + lo), max(0.5 * (hi - lo), 0.005)
    center_xy = center_l @ R  # box -> world
    return yaw, center_xy, half_l, hz, bottom


def _fit_box(P, N, F, table_z, rest, free_margin, delta, symmetry_weight=0.02):
    yaw0, cxy0, hxy0, hz0, bottom = _box_init(P, N, table_z, rest)
    yaw = torch.tensor(yaw0, dtype=_DT, requires_grad=True)
    cxy = _t(cxy0).clone().requires_grad_(True)
    lhxy = _t(np.log(hxy0)).clone().requires_grad_(True)
    lhz = torch.tensor(math.log(hz0), dtype=_DT, requires_grad=True)
    cz_free = torch.tensor(bottom + hz0, dtype=_DT, requires_grad=not rest)
    Pt, Ft = _t(P), _t(F) if len(F) else None

    def unpack():
        hz = lhz.exp()
        cz = (bottom + hz) if rest else cz_free
        center = torch.cat([cxy, cz.reshape(1)])
        half = torch.cat([lhxy.exp(), hz.reshape(1)])
        return center, half

    def loss():
        center, half = unpack()
        val = _huber(sdf_box(Pt, center, half, yaw), delta).mean()
        if Ft is not None:
            val = val + 10.0 * (torch.relu(free_margin - sdf_box(Ft, center, half, yaw)) ** 2).mean()
        # weak prior: an unseen side is probably like the seen one (pulls x/y extents together)
        val = val + symmetry_weight * delta * (half[0] - half[1]) ** 2
        return val

    params = [yaw, cxy, lhxy, lhz] + ([] if rest else [cz_free])
    _lbfgs(params, loss)
    center, half = unpack()
    center, half, y = center.detach(), half.detach(), float(yaw.detach())
    # canonical yaw in [-45, 45) deg with extents swapped accordingly
    half_np = half.numpy().copy()
    while y >= math.pi / 4:
        y -= math.pi / 2
        half_np[[0, 1]] = half_np[[1, 0]]
    while y < -math.pi / 4:
        y += math.pi / 2
        half_np[[0, 1]] = half_np[[1, 0]]
    half_c = _t(half_np)
    return {"center": center.numpy(), "half": half_np, "yaw": y, "params": 6 if rest else 7,
            "sdf": lambda x, c=center, h=half_c, yy=y: sdf_box(x, c, h, torch.tensor(yy, dtype=_DT))}  # fmt: skip


def _fit_cylinder(P, N, F, table_z, rest, free_margin, delta):
    side = np.abs(N[:, 2]) < 0.5
    circ = _circle_fit(P[side, :2]) if side.sum() >= 3 else None
    if circ is None or not (0.003 < circ[1] < 0.3):
        return None
    top_pts = P[N[:, 2] > 0.75, 2]
    top = top_pts.mean() if len(top_pts) else P[:, 2].max()
    bottom = table_z if (rest and table_z is not None) else P[:, 2].min()
    cxy = _t(circ[0]).clone().requires_grad_(True)
    lr = torch.tensor(math.log(circ[1]), dtype=_DT, requires_grad=True)
    lhz = torch.tensor(math.log(max(0.5 * (top - bottom), 0.004)), dtype=_DT, requires_grad=True)
    Pt, Ft = _t(P), _t(F) if len(F) else None

    def unpack():
        hz = lhz.exp()
        return torch.cat([cxy, (bottom + hz).reshape(1)]), lr.exp(), hz

    def loss():
        c, r, hz = unpack()
        val = _huber(sdf_cylinder(Pt, c, r, hz), delta).mean()
        if Ft is not None:
            val = val + 10.0 * (torch.relu(free_margin - sdf_cylinder(Ft, c, r, hz)) ** 2).mean()
        return val

    _lbfgs([cxy, lr, lhz], loss)
    c, r, hz = (v.detach() for v in unpack())
    return {"center": c.numpy(), "radius": float(r), "half_height": float(hz), "params": 4,
            "sdf": lambda x, c=c, r=r, hz=hz: sdf_cylinder(x, c, r, hz)}  # fmt: skip


def fit_shapes(
    points: np.ndarray,
    normals: np.ndarray,
    free: np.ndarray | None = None,
    table_z: float | None = None,
    rest_on_table: bool = True,
    noise_floor: float = 0.0007,
    free_margin: float = 0.0015,
    min_points: int = 6,
    max_object_size: float = 0.15,
) -> ShapeEstimate | None:
    """Fit the primitive models and return the best one (None with too few contacts).

    Args:
        points: Contacts on one object (M, 3).
        normals: Outward normals at the contacts (M, 3).
        free: Free-space points near the object (F, 3) that the object must not contain.
        table_z: Height of the support surface (for the box and cylinder bottoms).
        rest_on_table: Whether boxes and cylinders stand on the support surface.
        noise_floor: Expected contact noise [m] (limits how much a better fit can count).
        free_margin: Free points must be at least this far outside the fitted surface [m].
        min_points: Fewest contacts to attempt a fit.
        max_object_size: Largest plausible object extent [m]; larger fits are discarded.
    """
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(P) < min_points:
        return None
    N = np.asarray(normals, dtype=float).reshape(-1, 3)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    F = np.zeros((0, 3)) if free is None else np.asarray(free, dtype=float).reshape(-1, 3)
    delta = 2.0 * noise_floor
    fits = {
        "sphere": _fit_sphere(P, N, F, free_margin, delta),
        "box": _fit_box(P, N, F, table_z, rest_on_table, free_margin, delta),
        "cylinder": _fit_cylinder(P, N, F, table_z, rest_on_table, free_margin, delta),
    }
    m = len(P)
    Pt = _t(P)
    Ft = _t(F) if len(F) else None
    # plausibility: a hand-sized object, not much larger than the region its contacts span (a flat face also fits
    # a huge sphere or cylinder; such fits would send the next touches into empty space)
    spread = float(np.max(np.ptp(P, axis=0)))
    max_extent = min(max_object_size, spread + 0.06)
    scored: dict[str, dict] = {}
    for kind, fit in fits.items():
        if fit is None:
            continue
        extent = 2.0 * fit["radius"] if "radius" in fit else 2.0 * float(np.max(fit["half"]))
        if extent > max_extent:
            continue
        with torch.no_grad():
            d = fit["sdf"](Pt).numpy()
            violations = int((fit["sdf"](Ft).numpy() < -0.002).sum()) if Ft is not None else 0
        rms = float(np.sqrt(np.mean(d**2)))
        score = m * math.log(rms**2 + noise_floor**2) + fit["params"] * math.log(m) + 10.0 * violations
        scored[kind] = {"rms_mm": rms * 1000.0, "score": score, "free_violations": violations}
        fit["rms"], fit["score"] = rms, score
    if not scored:
        return None
    best = min(scored, key=lambda k: scored[k]["score"])
    fit = fits[best]
    if best == "sphere":
        r = fit["radius"]
        est = ShapeEstimate("sphere", "ball", fit["center"], np.full(3, 2 * r), 0.0, r)
    elif best == "box":
        size = 2.0 * fit["half"]
        label = "cube" if size.max() / max(size.min(), 1e-6) < 1.2 else "box"
        est = ShapeEstimate("box", label, fit["center"], size, fit["yaw"])
    else:
        r, hz = fit["radius"], fit["half_height"]
        est = ShapeEstimate("cylinder", "cylinder", fit["center"], np.array([2 * r, 2 * r, 2 * hz]), 0.0, r)
    est.rms, est.score, est.n_points, est.candidates = fit["rms"], fit["score"], m, scored
    return est
