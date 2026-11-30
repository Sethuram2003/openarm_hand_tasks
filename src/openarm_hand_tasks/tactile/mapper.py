# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Incremental tactile map: contacts -> objects -> implicit surfaces and recognised shapes (+ object tracking).

This is the "mapping" half of tactile SLAM. Every touch adds a contact (point, outward normal, force) and every
fingertip path that touched nothing adds free space. Contacts are grouped into objects (spatial clustering), and
each object keeps

* its contacts and the free space around it, **in its own frame** (object-centric map),
* a Gaussian-process implicit surface (:mod:`.gpis`) - the shape with its uncertainty,
* a recognised primitive (:mod:`.shapes`) - "a ball of 6 cm", used as the GPIS prior mean once known,
* its pose on the table (x, y, yaw), identity when the object was first touched.

The "localisation" half: when an object can move (it is pushed by the fingertip), a new contact that contradicts
a part of the model the map is already *sure* about means the object moved. The pose is then re-estimated by
aligning the new contacts with the implicit surface (Gauss-Newton on SE(2) with a small-motion prior), and the
contact is fused in the corrected object frame, so the map stays sharp instead of smearing (as in Suresh et al.,
"Tactile SLAM", ICRA 2021, here with a single-step registration instead of a factor graph).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .geometry import unit, voxel_downsample
from .gpis import GPIS, GPISConfig, sphere_prior
from .shapes import ShapeEstimate, fit_shapes, sphere_from_normals
from .surface import marching_tetrahedra


@dataclass
class MapConfig:
    """Map parameters (metres, radians)."""

    table_z: float | None = -0.003
    """Height of the support surface the objects stand on; None for an object held in the hand (no support, any
    orientation, every side can be touched)."""
    max_object_size: float = 0.15
    """Largest plausible object extent [m]."""
    support_height: float = 0.0025
    """Contacts lower than ``table_z`` + this belong to the support surface, not to an object."""
    cluster_radius: float = 0.035
    """A contact this close to an object's contacts belongs to that object."""
    merge_distance: float = 0.0012
    """A new contact this close to an old one replaces it (keeps the map bounded on repeated touches)."""
    free_voxel: float = 0.005
    """Free-space points are kept at most one per voxel of this size."""
    free_radius: float = 0.05
    """Free-space points within this distance of an object's contacts are used for it."""
    min_contacts_gpis: int = 3
    min_contacts_shape: int = 8
    use_shape_prior: bool = True
    """Use the recognised primitive as the GPIS prior mean (shape completion of unexplored sides)."""
    mesh_resolution: float = 0.0025
    mesh_margin: float = 0.02
    gpis: GPISConfig = field(default_factory=GPISConfig)
    track_motion: bool = False
    """Estimate object motion caused by touching (tactile SLAM). Leave off for objects that cannot move."""
    motion_gate: float = 4.0
    """Innovation (in standard deviations) above which a contact suggests that the object moved."""
    motion_confident_std: float = 0.0035
    """Only contradictions of parts of the model known better than this count as motion evidence."""
    motion_prior_std: tuple[float, float, float] = (0.01, 0.01, math.radians(10.0))
    """Prior std of one motion step (x, y, yaw): the smallest motion explaining the touch is preferred."""
    measurement_std: float = 0.0012


def _rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class ObjectModel:
    """One object of the map, stored in its own frame."""

    def __init__(self, oid: int, cfg: MapConfig, t: float):
        self.id = oid
        self.cfg = cfg
        self.pose = np.zeros(3)
        """(x, y, yaw) of the object frame in the environment frame; zero when first touched."""
        self.pose_history: list[tuple[float, list[float]]] = [(t, [0.0, 0.0, 0.0])]
        self._p: list[np.ndarray] = []
        self._n: list[np.ndarray] = []
        self.forces: list[float] = []
        self.times: list[float] = []
        self.sensors: list[int] = []
        self.arms: list[int] = []
        self.gt: list[int] = []
        self.free = np.zeros((0, 3))
        self.gpis: GPIS | None = None
        self.shape: ShapeEstimate | None = None
        self.dirty = True
        self._mesh_cache: tuple[int, tuple] | None = None
        self.version = 0
        self.motion_events: list[dict] = []

    # -- frames ---------------------------------------------------------------------------------------------

    def to_obj(self, p: np.ndarray) -> np.ndarray:
        x, y, th = self.pose
        return (np.asarray(p, dtype=float) - [x, y, 0.0]) @ _rot2(th)

    def to_env(self, p: np.ndarray) -> np.ndarray:
        x, y, th = self.pose
        return np.asarray(p, dtype=float) @ _rot2(th).T + [x, y, 0.0]

    def dir_to_obj(self, n: np.ndarray) -> np.ndarray:
        return np.asarray(n, dtype=float) @ _rot2(self.pose[2])

    def dir_to_env(self, n: np.ndarray) -> np.ndarray:
        return np.asarray(n, dtype=float) @ _rot2(self.pose[2]).T

    # -- data -----------------------------------------------------------------------------------------------

    @property
    def points(self) -> np.ndarray:
        """Contacts, object frame (M, 3)."""
        return np.array(self._p).reshape(-1, 3)

    @property
    def normals(self) -> np.ndarray:
        return np.array(self._n).reshape(-1, 3)

    @property
    def num_contacts(self) -> int:
        return len(self._p)

    def points_env(self) -> np.ndarray:
        return self.to_env(self.points) if self._p else np.zeros((0, 3))

    def normals_env(self) -> np.ndarray:
        return self.dir_to_env(self.normals) if self._n else np.zeros((0, 3))

    def distance_env(self, p: np.ndarray) -> float:
        """Distance from an environment-frame point to the nearest contact of this object."""
        if not self._p:
            return float("inf")
        return float(np.min(np.linalg.norm(self.points_env() - p, axis=1)))

    def add(self, p_env, n_env, force, t, sensor, arm, gt) -> None:
        p_o = self.to_obj(p_env)
        n_o = unit(self.dir_to_obj(n_env))
        if self._p:
            d = np.linalg.norm(self.points - p_o, axis=1)
            j = int(np.argmin(d))
            if d[j] < self.cfg.merge_distance:  # repeated touch: replace the old reading
                for lst in (self._p, self._n, self.forces, self.times, self.sensors, self.arms, self.gt):
                    lst.pop(j)
        self._p.append(p_o)
        self._n.append(n_o)
        self.forces.append(float(force))
        self.times.append(float(t))
        self.sensors.append(int(sensor))
        self.arms.append(int(arm))
        self.gt.append(int(gt))
        self.dirty = True

    def add_free(self, p_env: np.ndarray) -> None:
        if len(p_env) == 0:
            return
        f = np.vstack([self.free, self.to_obj(p_env)])
        self.free = f[voxel_downsample(f, self.cfg.free_voxel, keep="last")]
        self.dirty = True

    # -- estimation -----------------------------------------------------------------------------------------

    def center_estimate(self) -> np.ndarray:
        """Best guess of the object's centre, environment frame."""
        if self.shape is not None:
            return self.to_env(self.shape.center)
        P, N = self.points, self.normals
        sph = sphere_from_normals(P, N) if len(P) >= 3 else None
        if sph is not None and 0.005 < sph[1] < 0.15:
            return self.to_env(sph[0])
        if len(P):
            return self.to_env(P.mean(0) - 0.02 * unit(N.mean(0)))
        return self.to_env(np.zeros(3))

    def size_estimate(self) -> float:
        """Rough radius of the object."""
        if self.shape is not None:
            return float(0.5 * np.max(self.shape.size))
        P = self.points
        if len(P) < 2:
            return 0.025
        c = self.to_obj(self.center_estimate())
        return float(np.clip(np.median(np.linalg.norm(P - c, axis=1)), 0.01, 0.12))

    def _free_near(self) -> np.ndarray:
        if len(self.free) == 0 or not self._p:
            return np.zeros((0, 3))
        P = self.points
        d = np.min(np.linalg.norm(self.free[:, None, :] - P[None, :, :], axis=-1), axis=1)
        near = self.free[d < self.cfg.free_radius]
        dn = d[d < self.cfg.free_radius]
        if len(near) > self.cfg.gpis.max_free:
            near = near[np.argsort(dn)[: self.cfg.gpis.max_free]]
        return near

    def fit(self) -> None:
        """Refit the recognised shape and the implicit surface (object frame)."""
        if not self.dirty:
            return
        P, N = self.points, self.normals
        F = self._free_near()
        if len(P) >= self.cfg.min_contacts_shape:
            self.shape = fit_shapes(P, N, F, table_z=self.cfg.table_z, rest_on_table=self.cfg.table_z is not None,
                                    max_object_size=self.cfg.max_object_size)  # fmt: skip
        if len(P) >= self.cfg.min_contacts_gpis:
            if self.cfg.use_shape_prior and self.shape is not None:
                prior = self.shape.sdf
            else:
                sph = sphere_from_normals(P, N)
                if sph is not None and 0.005 < sph[1] < 0.15:
                    prior = sphere_prior(sph[0], sph[1], self.cfg.gpis.device)
                else:
                    prior = sphere_prior(P.mean(0) - 0.02 * unit(N.mean(0)), 0.02, self.cfg.gpis.device)
            self.gpis = GPIS(self.cfg.gpis, prior).fit(P, N, F)
        self.dirty = False
        self.version += 1

    def predict_env(self, x_env: np.ndarray, var: bool = True, grad: bool = False):
        """GPIS mean/variance/gradient at environment-frame points (gradient in the environment frame)."""
        mu, v, g = self.gpis.predict(self.to_obj(x_env), var=var, grad=grad)
        if g is not None:
            g = self.dir_to_env(g)
        return mu, v, g

    # -- tactile SLAM: object motion from contradicting touches ----------------------------------------------

    def check_motion(self, p_env: np.ndarray, t: float) -> dict | None:
        """If the new contacts contradict a confident part of the model, estimate the object's SE(2) motion."""
        cfg = self.cfg
        if self.gpis is None or self.num_contacts < 10:
            return None
        p_env = np.asarray(p_env, dtype=float).reshape(-1, 3)
        mu, var, _ = self.predict_env(p_env)
        std = np.sqrt(var)
        z = mu / np.sqrt(var + cfg.measurement_std**2)
        evidence = (np.abs(z) > cfg.motion_gate) & (std < cfg.motion_confident_std)
        if not evidence.any():
            return None
        c = self.center_estimate()
        sig = np.asarray(cfg.motion_prior_std)

        def residual(delta: np.ndarray) -> np.ndarray:
            # move the object by delta (rotation about its centre, then translation): where would the contacts be
            # on the old object? Equivalent to moving the contacts by the inverse motion.
            R = _rot2(-delta[2])
            q = (p_env - c - [delta[0], delta[1], 0.0]) @ R.T + c
            m, _, _ = self.predict_env(q, var=False)
            return np.concatenate([m / cfg.measurement_std, delta / sig])

        delta = np.zeros(3)
        for _ in range(8):  # Gauss-Newton with a numeric Jacobian
            r0 = residual(delta)
            J = np.zeros((len(r0), 3))
            for k, h in enumerate((1e-4, 1e-4, 1e-3)):
                d = delta.copy()
                d[k] += h
                J[:, k] = (residual(d) - r0) / h
            step = np.linalg.lstsq(J, -r0, rcond=None)[0]
            delta = delta + step
            if np.linalg.norm(step[:2]) < 1e-5 and abs(step[2]) < 1e-4:
                break
        after = residual(delta)[: len(p_env)] * cfg.measurement_std
        before = mu
        if np.max(np.abs(after)) > 3.0 * cfg.measurement_std or np.max(np.abs(after)) > 0.5 * np.max(np.abs(before)):
            return None  # not explained by a small rigid motion: treat as new shape information
        # apply: new pose = motion composed with the old pose (rotation about the current centre estimate)
        x, y, th = self.pose
        R = _rot2(delta[2])
        origin = (np.array([x, y, 0.0]) - c) @ R.T + c + [delta[0], delta[1], 0.0]
        self.pose = np.array([origin[0], origin[1], th + delta[2]])
        self.pose_history.append((float(t), [float(v) for v in self.pose]))
        event = {
            "t": float(t),
            "delta": [float(v) for v in delta],
            "residual_before_mm": float(np.max(np.abs(before)) * 1000),
            "residual_after_mm": float(np.max(np.abs(after)) * 1000),
        }
        self.motion_events.append(event)
        self._mesh_cache = None
        return event

    # -- surface --------------------------------------------------------------------------------------------

    def mesh(self, resolution: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """GPIS surface mesh in the environment frame: vertices (V, 3), faces (F, 3), vertex std (V,)."""
        if self.gpis is None:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros(0)
        res = resolution or self.cfg.mesh_resolution
        key = (self.version, res)
        if self._mesh_cache is not None and self._mesh_cache[0] == key:
            return self._mesh_cache[1]
        P = self.points
        lo = P.min(0) - self.cfg.mesh_margin
        hi = P.max(0) + self.cfg.mesh_margin
        if self.shape is not None:
            v_s, _ = self.shape.mesh()
            lo, hi = np.minimum(lo, v_s.min(0) - 0.01), np.maximum(hi, v_s.max(0) + 0.01)
        if self.cfg.table_z is not None:
            lo[2] = max(lo[2], self.cfg.table_z - 0.004)
        values, origin, spacing = self.gpis.grid(lo, hi, res)
        if self.cfg.table_z is not None:  # the object stands on the table: close the mesh there
            z = origin[2] + spacing[2] * np.arange(values.shape[2])
            values = np.maximum(values, (self.cfg.table_z - z)[None, None, :])
        verts, faces = marching_tetrahedra(values, origin, spacing)
        std = np.zeros(len(verts))
        if len(verts):
            _, var, _ = self.gpis.predict(verts, var=True)
            std = np.sqrt(var)
        out = (self.to_env(verts) if len(verts) else verts, faces, std)
        self._mesh_cache = (key, out)
        return out

    def summary(self) -> dict:
        info = {
            "id": self.id,
            "num_contacts": self.num_contacts,
            "num_free_points": int(len(self.free)),
            "pose_xy_yaw": [float(v) for v in self.pose],
            "center_env": [float(v) for v in self.center_estimate()],
            "motion_events": self.motion_events,
        }
        if self.shape is not None:
            s = self.shape.as_dict()
            s["center_env"] = [float(v) for v in self.to_env(self.shape.center)]
            s["yaw_env_deg"] = math.degrees(self.shape.yaw + self.pose[2])
            info["shape"] = s
        return info


class TactileMap:
    """All objects felt so far in one environment (environment frame)."""

    def __init__(self, cfg: MapConfig | None = None):
        self.cfg = cfg or MapConfig()
        self.objects: list[ObjectModel] = []
        self.support: list[np.ndarray] = []
        self.free_env = np.zeros((0, 3))
        self.events: list[dict] = []
        self.version = 0

    def add_contacts(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        forces: np.ndarray,
        t: float,
        sensors: np.ndarray | None = None,
        arm: int = -1,
        gt: np.ndarray | None = None,
    ) -> list[int]:
        """Fuse contacts (environment frame); returns the object id of each (-1 for the support surface)."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        normals = unit(np.asarray(normals, dtype=float).reshape(-1, 3))
        forces = np.asarray(forces, dtype=float).reshape(-1)
        m = len(points)
        sensors = np.full(m, -1) if sensors is None else np.asarray(sensors).reshape(-1)
        gt = np.full(m, -1) if gt is None else np.asarray(gt).reshape(-1)
        ids = []
        if self.cfg.table_z is None:
            on_object = np.ones(m, dtype=bool)
        else:
            on_object = points[:, 2] > self.cfg.table_z + self.cfg.support_height
        # group this batch by object first (motion is estimated once per object and batch). Contacts that belong to
        # no known object are clustered among themselves, so the fingertips of one touch start a single new object.
        batch: dict[int, list[int]] = {}
        owner = np.full(m, -1)
        unknown: list[int] = []
        for i in range(m):
            if not on_object[i]:
                self.support.append(points[i])
                continue
            obj = self.nearest_object(points[i], self.cfg.cluster_radius)
            if obj is None:
                unknown.append(i)
            else:
                owner[i] = obj.id
        while unknown:
            seed = unknown.pop(0)
            group, frontier = [seed], [seed]
            while frontier:
                j = frontier.pop()
                near = [k for k in unknown if np.linalg.norm(points[k] - points[j]) < self.cfg.cluster_radius]
                for k in near:
                    unknown.remove(k)
                group += near
                frontier += near
            obj = ObjectModel(len(self.objects), self.cfg, t)
            centre = points[group].mean(0)
            near_free = self.free_env[np.linalg.norm(self.free_env - centre, axis=1) < self.cfg.free_radius + 0.03]
            obj.add_free(near_free)
            self.objects.append(obj)
            owner[group] = obj.id
        for i in range(m):
            ids.append(int(owner[i]))
            if owner[i] >= 0:
                batch.setdefault(int(owner[i]), []).append(i)
        for oid, idx in batch.items():
            obj = self.objects[oid]
            if self.cfg.track_motion:
                obj.fit()
                event = obj.check_motion(points[idx], t)
                if event is not None:
                    self.events.append({"object": oid, **event})
            for i in idx:
                obj.add(points[i], normals[i], forces[i], t, sensors[i], arm, gt[i])
        if m:
            self.version += 1
        return ids

    def add_free(self, points: np.ndarray) -> None:
        """Fingertip positions that touched nothing (environment frame)."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.cfg.table_z is not None:
            points = points[points[:, 2] > self.cfg.table_z]
        if len(points) == 0:
            return
        f = np.vstack([self.free_env, points])
        self.free_env = f[voxel_downsample(f, self.cfg.free_voxel, keep="last")]
        for obj in self.objects:
            if not obj.num_contacts:
                continue
            d = np.min(np.linalg.norm(points[:, None, :] - obj.points_env()[None, :, :], axis=-1), axis=1)
            obj.add_free(points[d < self.cfg.free_radius])
        self.version += 1

    def nearest_object(self, p: np.ndarray, max_distance: float) -> ObjectModel | None:
        """The object a contact at ``p`` belongs to: near its contacts, or near its estimated surface."""
        best, best_d = None, max_distance
        for obj in self.objects:
            d = obj.distance_env(p)
            if obj.num_contacts >= 3:  # a touch on a not yet touched side of a known object
                d = min(d, max(0.0, float(np.linalg.norm(p - obj.center_estimate())) - obj.size_estimate()))
            if d < best_d:
                best, best_d = obj, d
        return best

    def objects_in_region(self, center_xy: np.ndarray, half_xy: np.ndarray, margin: float = 0.03) -> list[ObjectModel]:
        out = []
        for obj in self.objects:
            if not obj.num_contacts:
                continue
            c = obj.center_estimate()
            if np.all(np.abs(c[:2] - np.asarray(center_xy)) <= np.asarray(half_xy) + margin):
                out.append(obj)
        return out

    def refit(self) -> None:
        self._merge_strays()
        for obj in self.objects:
            if obj.num_contacts:
                obj.fit()

    def _merge_strays(self, max_contacts: int = 2) -> None:
        """Fold objects of one or two contacts into a larger object whose estimated surface they lie on."""
        for small in self.objects:
            if not 0 < small.num_contacts <= max_contacts:
                continue
            P, N = small.points_env(), small.normals_env()
            target = None
            for big in self.objects:
                if big is small or big.num_contacts < 3:
                    continue
                gap = np.linalg.norm(P - big.center_estimate(), axis=1) - big.size_estimate()
                if np.all(gap < self.cfg.cluster_radius):
                    target = big
                    break
            if target is None:
                continue
            for i in range(len(P)):
                target.add(P[i], N[i], small.forces[i], small.times[i], small.sensors[i], small.arms[i], small.gt[i])
            for lst in (small._p, small._n, small.forces, small.times, small.sensors, small.arms, small.gt):
                lst.clear()
            small.dirty = True

    @property
    def num_contacts(self) -> int:
        return sum(o.num_contacts for o in self.objects)

    def summary(self) -> list[dict]:
        self.refit()
        return [o.summary() for o in self.objects if o.num_contacts]

    # -- export ---------------------------------------------------------------------------------------------

    def save(self, directory: str, ground_truth: list[dict] | None = None, extra: dict | None = None) -> dict:
        """Write the map: contacts (.ply), surface and recognised-shape meshes (.obj), arrays (.npz), summary (.json).

        Args:
            directory: Output folder (created).
            ground_truth: Optional true objects for evaluation, each a dict with ``kind`` ("box"/"sphere"),
                ``center`` (3,), ``size`` (3,) for boxes or ``radius`` for spheres, ``yaw`` (rad).
            extra: Extra entries for the summary.
        """
        from .evaluation import evaluate_object
        from .io import write_obj, write_ply

        os.makedirs(directory, exist_ok=True)
        self.refit()
        report = {"objects": [], **(extra or {})}
        arrays = {"free": self.free_env, "support": np.array(self.support).reshape(-1, 3)}
        for obj in self.objects:
            if not obj.num_contacts:
                continue
            P, N = obj.points_env(), obj.normals_env()
            write_ply(os.path.join(directory, f"object{obj.id}_contacts.ply"), P, N)
            verts, faces, std = obj.mesh()
            if len(faces):
                write_obj(os.path.join(directory, f"object{obj.id}_surface.obj"), verts, faces)
            if obj.shape is not None:
                sv, sf = obj.shape.mesh()
                write_obj(os.path.join(directory, f"object{obj.id}_{obj.shape.label}.obj"), obj.to_env(sv), sf)
            info = obj.summary()
            if ground_truth:
                info["evaluation"] = evaluate_object(obj, ground_truth)
            report["objects"].append(info)
            arrays.update({
                f"object{obj.id}_points": P, f"object{obj.id}_normals": N,
                f"object{obj.id}_forces": np.array(obj.forces), f"object{obj.id}_times": np.array(obj.times),
                f"object{obj.id}_sensors": np.array(obj.sensors), f"object{obj.id}_arms": np.array(obj.arms),
                f"object{obj.id}_gt": np.array(obj.gt), f"object{obj.id}_surface_verts": verts,
                f"object{obj.id}_surface_faces": faces, f"object{obj.id}_surface_std": std,
                f"object{obj.id}_pose_history": np.array([[t, *p] for t, p in obj.pose_history]),
            })  # fmt: skip
        np.savez_compressed(os.path.join(directory, "map.npz"), **arrays)
        with open(os.path.join(directory, "summary.json"), "w") as f:
            json.dump(report, f, indent=2, default=float)
        return report
