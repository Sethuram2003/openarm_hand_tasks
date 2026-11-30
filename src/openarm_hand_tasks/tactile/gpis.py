# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gaussian-process implicit surface (GPIS): the object's shape as a probabilistic signed-distance field.

The surface is the zero level set of ``f`` (negative inside the object, positive outside). ``f`` has a Gaussian
process prior: a mean shape ``m(x)`` (a sphere around the contacts at first, the best-fitting primitive once one
is known, as in Martens et al. 2016) plus a Matérn-5/2 residual. Touches give observations:

* every contact point:                     f(p)            = 0     (surface)
* a point just outside along the normal:   f(p + e n)      = +e    (encodes the normal, Carr et al. 2001)
* a point just inside along the normal:    f(p - e n)      = -e
* fingertip positions that touched nothing: f(x)           >~ +d   (free space, weak; like the free cells of
  an occupancy-grid SLAM map)

The posterior mean gives the shape, its gradient the surface normal, and its standard deviation says where the
shape is still unknown, which drives active exploration ("touch where you are least sure"). References: Williams &
Fitzgibbon 2006 (GPIS), Dragiev et al. 2011 (GPIS for grasping and tactile exploration), Yi et al. 2016 (active
tactile exploration with GPs), Suresh et al. 2021 (Tactile SLAM).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

PriorMean = Callable[[torch.Tensor], torch.Tensor]
"""Maps query points (Q, 3) to prior signed distances (Q,). Must be differentiable with torch autograd."""


def outside_inference_mode(fn):
    """Run ``fn`` in normal (autograd-capable) mode even when called inside ``torch.inference_mode()``.

    Isaac Lab scripts step the simulator inside inference mode. Fits need autograd (shape fitting, surface normals)
    and keep tensors that later calls use, which inference tensors would not allow.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.inference_mode(False):
            return fn(*args, **kwargs)

    return wrapper


@dataclass
class GPISConfig:
    """Hyper-parameters (metres). Tuned for hand-sized objects (2-10 cm)."""

    length_scale: float = 0.022
    """Correlation length of the residual from the prior shape."""
    signal_std: float = 0.012
    """Prior standard deviation of the residual: how far the true surface may be from the prior shape."""
    surface_noise: float = 0.0012
    """Std of contact observations (sensor localisation + kinematics)."""
    normal_offset: float = 0.004
    """Distance of the off-surface points placed along the contact normal."""
    normal_noise: float = 0.0018
    """Std of the off-surface observations (normal error times the offset, plus the surface noise)."""
    free_value: float = 0.006
    """Value assumed for free-space points (they are at least this far outside)."""
    free_noise: float = 0.005
    """Std of the free-space observations (weak: free points only bound the surface)."""
    max_free: int = 250
    """Most free-space points used in one fit (the nearest to the object are kept)."""
    jitter: float = 1e-10
    device: str = "cpu"


@outside_inference_mode
def sphere_prior(center: np.ndarray, radius: float, device: str = "cpu") -> PriorMean:
    """Prior mean: signed distance to a sphere."""
    c = torch.as_tensor(np.asarray(center, dtype=float), dtype=torch.float64, device=device)

    def prior(x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(((x - c) ** 2).sum(-1) + 1e-12) - radius

    return prior


def _sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a * a).sum(-1)[:, None] + (b * b).sum(-1)[None, :] - 2.0 * a @ b.T).clamp_min(0.0)


class GPIS:
    """Gaussian-process implicit surface fitted to tactile observations."""

    def __init__(self, cfg: GPISConfig | None = None, prior: PriorMean | None = None):
        self.cfg = cfg or GPISConfig()
        self.prior: PriorMean = prior or (lambda x: torch.zeros(x.shape[0], dtype=x.dtype, device=x.device))
        self.X: torch.Tensor | None = None
        self.L: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None
        self.num_observations = 0

    # -- kernel ----------------------------------------------------------------------------------------------

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Matérn-5/2 covariance."""
        ell, sf2 = self.cfg.length_scale, self.cfg.signal_std**2
        r = torch.sqrt(_sqdist(a, b) + 1e-14)
        s = math.sqrt(5.0) * r / ell
        return sf2 * (1.0 + s + s * s / 3.0) * torch.exp(-s)

    # -- fitting ---------------------------------------------------------------------------------------------

    @outside_inference_mode
    def fit(self, points: np.ndarray, normals: np.ndarray | None = None, free: np.ndarray | None = None) -> GPIS:
        """Condition the GP on contacts (M, 3), their outward normals (M, 3) and free-space points (F, 3)."""
        cfg = self.cfg
        dev, dt = cfg.device, torch.float64
        pts = torch.as_tensor(np.asarray(points, dtype=float).reshape(-1, 3), dtype=dt, device=dev)
        xs, ys = [pts], [torch.zeros(len(pts), dtype=dt, device=dev)]
        noise = [torch.full((len(pts),), cfg.surface_noise**2, dtype=dt, device=dev)]
        if normals is not None and len(pts) > 0:
            nrm = torch.as_tensor(np.asarray(normals, dtype=float).reshape(-1, 3), dtype=dt, device=dev)
            nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            e = cfg.normal_offset
            xs += [pts + e * nrm, pts - e * nrm]
            ys += [torch.full((len(pts),), e, dtype=dt, device=dev), torch.full((len(pts),), -e, dtype=dt, device=dev)]
            noise += [torch.full((len(pts),), cfg.normal_noise**2, dtype=dt, device=dev)] * 2
        if free is not None and len(free) > 0:
            fr = torch.as_tensor(np.asarray(free, dtype=float).reshape(-1, 3), dtype=dt, device=dev)
            xs.append(fr)
            ys.append(torch.full((len(fr),), cfg.free_value, dtype=dt, device=dev))
            noise.append(torch.full((len(fr),), cfg.free_noise**2, dtype=dt, device=dev))
        X = torch.cat(xs)
        y = torch.cat(ys)
        with torch.no_grad():
            resid = y - self.prior(X)
            K = self.kernel(X, X) + torch.diag(torch.cat(noise))
            jitter = cfg.jitter * cfg.signal_std**2
            for _ in range(6):
                try:
                    L = torch.linalg.cholesky(K + jitter * torch.eye(len(X), dtype=dt, device=dev))
                    break
                except torch.linalg.LinAlgError:
                    jitter *= 100.0
            else:  # pragma: no cover - numerically hopeless input
                raise RuntimeError("GPIS covariance is not positive definite.")
            self.alpha = torch.cholesky_solve(resid[:, None], L)[:, 0]
        self.X, self.L = X, L
        self.num_observations = len(X)
        return self

    # -- prediction ------------------------------------------------------------------------------------------

    @outside_inference_mode
    def predict(
        self, x: np.ndarray | torch.Tensor, var: bool = True, grad: bool = False, chunk: int = 4096
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Posterior mean (Q,), variance (Q,) and mean gradient (Q, 3) at query points (Q, 3), as numpy."""
        dev, dt = self.cfg.device, torch.float64
        xq = torch.as_tensor(np.asarray(x, dtype=float).reshape(-1, 3), dtype=dt, device=dev)
        means, variances, grads = [], [], []
        sf2 = self.cfg.signal_std**2
        for start in range(0, len(xq), chunk):
            q = xq[start : start + chunk]
            if grad:
                with torch.enable_grad():
                    q = q.detach().clone().requires_grad_(True)
                    mu = self._mean(q)
                    (g,) = torch.autograd.grad(mu.sum(), q)
                grads.append(g.detach())
                mu = mu.detach()
            else:
                with torch.no_grad():
                    mu = self._mean(q)
            means.append(mu)
            if var:
                with torch.no_grad():
                    if self.X is None:
                        variances.append(torch.full((len(q),), sf2, dtype=dt, device=dev))
                    else:
                        v = torch.linalg.solve_triangular(self.L, self.kernel(self.X, q.detach()), upper=False)
                        variances.append((sf2 - (v * v).sum(0)).clamp_min(1e-12))
        mean = torch.cat(means).cpu().numpy() if means else np.zeros(0)
        variance = torch.cat(variances).cpu().numpy() if var and variances else None
        gradient = torch.cat(grads).cpu().numpy() if grad and grads else None
        return mean, variance, gradient

    def _mean(self, q: torch.Tensor) -> torch.Tensor:
        mu = self.prior(q)
        if self.X is not None:
            mu = mu + self.kernel(q, self.X) @ self.alpha
        return mu

    # -- queries used by the explorer -------------------------------------------------------------------------

    @outside_inference_mode
    def cast_rays(
        self, origins: np.ndarray, dirs: np.ndarray, t_max: float, step: float = 0.0015
    ) -> dict[str, np.ndarray]:
        """First outside-to-inside crossing of the mean surface along rays.

        Returns ``hit`` (R,), ``t`` (R,), ``point`` (R, 3), ``std`` (R,) at the crossing (or at the ray point of
        lowest mean when there is no crossing), and ``outside_start`` (R,) whether the ray starts outside.
        """
        origins = np.asarray(origins, dtype=float).reshape(-1, 3)
        dirs = np.asarray(dirs, dtype=float).reshape(-1, 3)
        ts = np.arange(0.0, t_max + 1e-9, step)
        pts = origins[:, None, :] + ts[None, :, None] * dirs[:, None, :]
        mu, _, _ = self.predict(pts.reshape(-1, 3), var=False)
        mu = mu.reshape(len(origins), len(ts))
        inside = mu < 0.0
        outside_start = ~inside[:, 0]
        first = np.argmax(inside, axis=1)
        hit = inside.any(axis=1) & outside_start & (first > 0)
        idx = np.where(hit, first, np.argmin(mu, axis=1))
        rows = np.arange(len(origins))
        t_hit = ts[idx].astype(float)
        prev = np.clip(idx - 1, 0, None)
        m0, m1 = mu[rows, prev], mu[rows, idx]
        frac = np.where(hit, m0 / np.maximum(m0 - m1, 1e-12), 0.0)
        t_hit = np.where(hit, ts[prev] + frac * step, t_hit)
        point = origins + t_hit[:, None] * dirs
        mu_at, var, _ = self.predict(point, var=True)
        return {
            "hit": hit,
            "t": t_hit,
            "point": point,
            "std": np.sqrt(var),
            "mu": mu_at,
            "outside_start": outside_start,
        }

    @outside_inference_mode
    def grid(self, lo: np.ndarray, hi: np.ndarray, resolution: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean on a regular grid: (values (nx, ny, nz), origin (3,), spacing (3,))."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        n = np.maximum(np.ceil((hi - lo) / resolution).astype(int) + 1, 2)
        axes = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        mu, _, _ = self.predict(mesh, var=False)
        spacing = (hi - lo) / (n - 1)
        return mu.reshape(*n), lo, spacing
