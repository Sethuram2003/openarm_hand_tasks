# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tactile exploration skill: where to touch next, and how to touch safely (one arm, one index fingertip).

Like a person feeling for an object on a table without looking, each arm

1. **searches** its part of the table with slanted guarded sweeps of the fingertip until it bumps into something,
2. **pokes around** the first contact from a few directions to get a first idea of the object,
3. **explores actively**: it asks the map's implicit surface where the object's shape is *least certain* among the
   surface points its fingertip can reach (inside the reachable approach cone), and touches there next
   ("next-best touch"); a fixed systematic pattern is available as a baseline,
4. stops when every reachable part of the surface is known to within ``stop_std`` (or after ``max_probes``).

Every touch is a **guarded move**: the fingertip travels slowly along its approach direction and stops the moment
any fingertip sensor reports a contact (or the fingertip is blocked, or reaches the table), dwells briefly to
average the reading, records the reading in the map, and retracts. The path it swept without touching anything is
recorded as free space. Transit moves go up and over the object with the finger in a comfortable orientation.

The agent only sees what the real robot would: its fingertip pose (forward kinematics) and the tactile readings.
It outputs a fingertip target (position and finger-axis direction) for the arm's fingertip IK controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import ApproachCone, angle_between, direction, perpendicular_basis, turn_towards, unit
from .mapper import ObjectModel, TactileMap


@dataclass
class ExplorerConfig:
    """Parameters of one arm's exploration (metres, seconds, degrees where named)."""

    region_center: tuple[float, float] = (0.45, -0.20)
    """Centre of the part of the table this arm searches (environment frame)."""
    region_half: tuple[float, float] = (0.04, 0.04)
    table_z: float = -0.003
    cone: ApproachCone = field(default_factory=ApproachCone)
    """Approach directions the arm can use (from the reachability study of the task)."""
    # -- motion
    transit_speed: float = 0.12
    probe_speed: float = 0.03
    search_speed: float = 0.05
    turn_rate: float = 1.5
    """rad/s: how fast the commanded finger axis may turn."""
    standoff: float = 0.04
    """A probe starts this far before the expected surface."""
    overshoot: float = 0.025
    """A probe continues at most this far past the expected surface."""
    retract: float = 0.03
    lift: float = 0.035
    """Transit height above the highest contact of the object."""
    table_clearance: float = 0.008
    """The fingertip is never commanded below the table top plus this (the pad is about 8 mm thick)."""
    reach_tolerance: float = 0.006
    reach_axis_tolerance_deg: float = 8.0
    reach_timeout: float = 2.5
    settle_time: float = 0.5
    contact_dwell: float = 0.06
    creep_speed: float = 0.006
    """After the first touch, the fingertip creeps on at this speed until the sensor reports a contact."""
    creep_distance: float = 0.003
    """Farthest the fingertip creeps after the first touch before giving up (touched something unmapped)."""
    stall_distance: float = 0.02
    """Commanded fingertip this far ahead of the real one means it is blocked by something it cannot feel."""
    free_spacing: float = 0.004
    free_contact_margin: float = 0.004
    # -- exploration
    strategy: str = "active"
    """"active" (next-best touch from the GPIS uncertainty) or "systematic" (fixed pattern around the object)."""
    max_probes: int = 40
    init_contacts: int = 6
    """Contacts collected with the initial pokes before active exploration starts."""
    stop_std: float = 0.0015
    """Stop when the best candidate's surface uncertainty (std, m) is below this."""
    search_elevation_deg: float = 35.0
    search_height: float = 0.11
    candidate_elevations: int = 5
    candidate_azimuths: int = 5
    candidate_offsets: int = 5
    seed: int = 0


@dataclass
class HandReading:
    """What the fingertip sensors of one hand report at one control step (environment frame)."""

    contact: np.ndarray
    """(S,) bool: sensor reports a contact with a valid location."""
    points: np.ndarray
    """(S, 3) contact locations."""
    normals: np.ndarray
    """(S, 3) outward surface normals at the contacts."""
    forces: np.ndarray
    """(S,) normal force magnitudes [N]."""
    touching: bool = False
    """Some sensor of this hand feels force (also from surfaces without a contact location, e.g. the table)."""
    sensor_ids: np.ndarray | None = None
    gt: np.ndarray | None = None
    """(S,) true object index of each contact, evaluation only (the agent never uses it)."""

    @staticmethod
    def empty(num_sensors: int) -> HandReading:
        return HandReading(np.zeros(num_sensors, bool), np.zeros((num_sensors, 3)), np.zeros((num_sensors, 3)),
                           np.zeros(num_sensors))  # fmt: skip


@dataclass
class Probe:
    kind: str
    start: np.ndarray
    direction: np.ndarray
    max_travel: float
    aim: np.ndarray
    speed: float
    score: float = 0.0


@dataclass
class _Waypoint:
    pos: np.ndarray
    axis: np.ndarray
    speed: float


class ExplorationAgent:
    """Tactile exploration of one arm (see module doc). Call :meth:`step` once per control step."""

    def __init__(self, cfg: ExplorerConfig, tactile_map: TactileMap, arm: int = 0, name: str = "arm"):
        self.cfg = cfg
        self.map = tactile_map
        self.arm = arm
        self.name = name
        self.rng = np.random.default_rng(cfg.seed + 17 * arm)
        self.state = "settle"
        self.t0: float | None = None
        self.t_prev: float | None = None
        self.home_pos: np.ndarray | None = None
        self.home_axis: np.ndarray | None = None
        self.cmd_pos: np.ndarray | None = None
        self.cmd_axis: np.ndarray | None = None
        self.probe: Probe | None = None
        self.waypoints: list[_Waypoint] = []
        self.reached_cmd_since: float | None = None
        self.travel = 0.0
        self.creep_from: np.ndarray | None = None
        self.dwell_until = 0.0
        self.dwell_readings: list[HandReading] = []
        self.free_buffer: list[np.ndarray] = []
        self.contact_tcp: np.ndarray | None = None
        self.object_id: int | None = None
        self.search_queue: list[np.ndarray] | None = None
        self.init_queue: list[tuple[float, float]] | None = None
        self.systematic_queue: list[tuple[float, float, float, float]] | None = None
        self.failed_aims: list[np.ndarray] = []
        self.missed_aims: list[np.ndarray] = []
        self.log: list[dict] = []
        self.n_probes = 0
        self.n_contacts = 0
        self.status = "settling"
        self.last_best_std: float | None = None

    # ------------------------------------------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.state == "done"

    def step(self, t: float, tcp_pos: np.ndarray, tcp_axis: np.ndarray, reading: HandReading):
        """Advance one control step; returns the commanded fingertip (position (3,), finger axis (3,))."""
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        tcp_axis = unit(np.asarray(tcp_axis, dtype=float))
        if self.t0 is None:
            self.t0 = self.t_prev = t
            self.cmd_pos, self.cmd_axis = tcp_pos.copy(), tcp_axis.copy()
        dt = max(t - self.t_prev, 0.0)
        self.t_prev = t
        handler = getattr(self, f"_state_{self.state}")
        handler(t, dt, tcp_pos, tcp_axis, reading)
        return self.cmd_pos.copy(), self.cmd_axis.copy()

    def target_object(self) -> ObjectModel | None:
        if self.object_id is not None and self.object_id < len(self.map.objects):
            obj = self.map.objects[self.object_id]
            if obj.num_contacts:
                return obj
            self.object_id = None  # merged into another object
        objs = self.map.objects_in_region(self.cfg.region_center, self.cfg.region_half)
        if objs:
            self.object_id = max(objs, key=lambda o: o.num_contacts).id
            return self.map.objects[self.object_id]
        return None

    # ------------------------------------------------------------------------------------------------------
    # states
    # ------------------------------------------------------------------------------------------------------

    def _state_settle(self, t, dt, tcp, axis, reading):
        self.cmd_pos, self.cmd_axis = tcp.copy(), axis.copy()
        if t - self.t0 >= self.cfg.settle_time:
            self.home_pos, self.home_axis = tcp.copy(), axis.copy()
            self.state = "plan"

    def _state_plan(self, t, dt, tcp, axis, reading):
        probe = self._next_probe(tcp)
        if probe is None:
            self._go_home(tcp)
            return
        self.probe = probe
        self.n_probes += 1
        self.status = f"probe {self.n_probes} ({probe.kind})"
        self.waypoints = self._transit(tcp, probe)
        self.reached_cmd_since = None
        self.state = "transit"

    def _state_transit(self, t, dt, tcp, axis, reading):
        if not self.waypoints:
            self.state = "guarded"
            self.travel = 0.0
            self.creep_from = None
            self.free_buffer = [tcp.copy()]
            return
        wp = self.waypoints[0]
        if reading.touching or reading.contact.any():
            # bumped into something on the way: back off against the motion and plan again
            motion = wp.pos - tcp
            self._finish_probe(t, "bumped", tcp)
            self._start_retract(tcp, -unit(motion) if np.linalg.norm(motion) > 1e-6 else -axis)
            return
        if not self._move_cmd(wp.pos, wp.axis, wp.speed, dt):
            return
        self.reached_cmd_since = t if self.reached_cmd_since is None else self.reached_cmd_since
        arrived = np.linalg.norm(tcp - wp.pos) < self.cfg.reach_tolerance and (
            math.degrees(angle_between(axis, wp.axis)) < self.cfg.reach_axis_tolerance_deg
        )
        if arrived:
            self.waypoints.pop(0)
            self.reached_cmd_since = None
        elif t - self.reached_cmd_since > self.cfg.reach_timeout:
            # the arm cannot get there (joint limits, singularity): give the probe up and plan another one
            self._finish_probe(t, "unreachable", tcp)
            self.cmd_pos = tcp.copy()
            self.waypoints = []
            self.state = "plan"

    def _state_guarded(self, t, dt, tcp, axis, reading):
        p = self.probe
        if reading.contact.any():
            self._start_dwell(t, tcp, reading)
            return
        if reading.touching and self.creep_from is None:
            # first touch, but the force is still below what the sensor reports: creep on gently
            self.creep_from = tcp.copy()
        if self.creep_from is not None:
            if np.linalg.norm(tcp - self.creep_from) > self.cfg.creep_distance or not reading.touching:
                # pressed on without a reading (a light grazing touch, the table, an unsensed part of the hand):
                # give up, but the way up to the first touch was free
                fb = np.array(self.free_buffer)
                keep = np.linalg.norm(fb - self.creep_from, axis=1) > self.cfg.free_contact_margin
                self.map.add_free(fb[keep])
                self._finish_probe(t, "touched-unmapped", tcp)
                self._start_retract(tcp, -p.direction)
                return
            self.cmd_pos = self.cmd_pos + p.direction * self.cfg.creep_speed * dt
            self.cmd_axis = p.direction.copy()
            return
        speed = p.speed
        self.travel = min(self.travel + speed * dt, p.max_travel)
        target = p.start + p.direction * self.travel
        floor = self.cfg.table_z + self.cfg.table_clearance
        at_floor = target[2] <= floor
        if at_floor:
            target[2] = floor
        self.cmd_pos, self.cmd_axis = target, p.direction.copy()
        if np.linalg.norm(tcp - self.free_buffer[-1]) >= self.cfg.free_spacing:
            self.free_buffer.append(tcp.copy())
        if np.linalg.norm(target - tcp) > self.cfg.stall_distance:
            self._finish_probe(t, "blocked", tcp)
            self._start_retract(tcp, -p.direction)
            return
        if (self.travel >= p.max_travel or at_floor) and np.linalg.norm(target - tcp) < self.cfg.reach_tolerance:
            self.map.add_free(np.array(self.free_buffer + [tcp]))
            self.missed_aims.append(p.aim.copy())
            self._finish_probe(t, "miss", tcp)
            self._start_retract(tcp, -p.direction)

    def _start_dwell(self, t, tcp, reading):
        self.cmd_pos = tcp.copy()  # stop pushing
        self.contact_tcp = tcp.copy()
        self.dwell_until = t + self.cfg.contact_dwell
        self.dwell_readings = [reading]
        self.state = "dwell"

    def _state_dwell(self, t, dt, tcp, axis, reading):
        self.cmd_pos = self.contact_tcp.copy()
        if reading.contact.any():
            self.dwell_readings.append(reading)
        if t < self.dwell_until:
            return
        n_added = self._fuse_dwell(t)
        if self.free_buffer:
            fb = np.array(self.free_buffer)
            keep = np.linalg.norm(fb - self.contact_tcp, axis=1) > self.cfg.free_contact_margin
            self.map.add_free(fb[keep])
        self._finish_probe(t, "contact" if n_added else "touched-unmapped", tcp, n_added)
        self._start_retract(tcp, -self.probe.direction)

    def _state_retract(self, t, dt, tcp, axis, reading):
        wp = self.waypoints[0]
        at_cmd = self._move_cmd(wp.pos, wp.axis, wp.speed, dt)
        if at_cmd:
            self.reached_cmd_since = t if self.reached_cmd_since is None else self.reached_cmd_since
            if np.linalg.norm(tcp - wp.pos) < self.cfg.reach_tolerance or t - self.reached_cmd_since > 1.0:
                self.waypoints = []
                self.reached_cmd_since = None
                self.state = "plan"

    def _state_home(self, t, dt, tcp, axis, reading):
        if not self.waypoints:
            self.state = "done"
            return
        wp = self.waypoints[0]
        if self._move_cmd(wp.pos, wp.axis, wp.speed, dt):
            self.reached_cmd_since = t if self.reached_cmd_since is None else self.reached_cmd_since
            if np.linalg.norm(tcp - wp.pos) < 2 * self.cfg.reach_tolerance or t - self.reached_cmd_since > 2.0:
                self.waypoints.pop(0)
                self.reached_cmd_since = None

    def _state_done(self, t, dt, tcp, axis, reading):
        pass

    # ------------------------------------------------------------------------------------------------------
    # motion helpers
    # ------------------------------------------------------------------------------------------------------

    def _move_cmd(self, goal_pos, goal_axis, speed, dt) -> bool:
        d = goal_pos - self.cmd_pos
        n = float(np.linalg.norm(d))
        step = speed * dt
        self.cmd_pos = goal_pos.copy() if n <= step else self.cmd_pos + d / n * step
        self.cmd_axis = turn_towards(self.cmd_axis, goal_axis, self.cfg.turn_rate * dt)
        return n <= step and angle_between(self.cmd_axis, goal_axis) < 1e-3

    def _safe_height(self) -> float:
        obj = self.target_object()
        top = self.cfg.table_z + 0.07
        if obj is not None and obj.num_contacts:
            top = max(top - 0.03, float(obj.points_env()[:, 2].max()))
        return top + self.cfg.lift

    def _transit(self, tcp, probe: Probe) -> list[_Waypoint]:
        z_safe = max(self._safe_height(), probe.start[2] + 0.02)
        comfy = self.home_axis
        lift = tcp.copy()
        lift[2] = max(tcp[2], z_safe)
        via = probe.start - probe.direction * 0.03
        via[2] = max(via[2], z_safe)
        v = self.cfg.transit_speed
        return [_Waypoint(lift, comfy, v), _Waypoint(via, comfy, v), _Waypoint(probe.start, probe.direction, v)]

    def _start_retract(self, tcp, back_dir):
        goal = tcp + unit(back_dir) * self.cfg.retract
        goal[2] = max(goal[2], self.cfg.table_z + 0.01)
        self.waypoints = [_Waypoint(goal, self.cmd_axis.copy(), self.cfg.transit_speed)]
        self.reached_cmd_since = None
        self.state = "retract"

    def _go_home(self, tcp):
        z_safe = max(self._safe_height(), self.home_pos[2])
        lift = tcp.copy()
        lift[2] = max(tcp[2], z_safe)
        above_home = self.home_pos.copy()
        above_home[2] = max(above_home[2], z_safe)
        v = self.cfg.transit_speed
        self.waypoints = [_Waypoint(lift, self.home_axis, v), _Waypoint(above_home, self.home_axis, v),
                          _Waypoint(self.home_pos, self.home_axis, v)]  # fmt: skip
        self.reached_cmd_since = None
        self.status = f"done after {self.n_probes} probes, {self.n_contacts} contacts"
        self.state = "home"

    # ------------------------------------------------------------------------------------------------------
    # recording
    # ------------------------------------------------------------------------------------------------------

    def _fuse_dwell(self, t) -> int:
        """Average each sensor's readings over the dwell and add them to the map."""
        rs = self.dwell_readings
        S = len(rs[0].contact)
        pts, nrm, frc, sid, gts = [], [], [], [], []
        for s in range(S):
            hits = [r for r in rs if r.contact[s]]
            if not hits:
                continue
            pts.append(np.mean([r.points[s] for r in hits], axis=0))
            nrm.append(unit(np.mean([r.normals[s] for r in hits], axis=0)))
            frc.append(float(np.max([r.forces[s] for r in hits])))
            sid.append(int(hits[0].sensor_ids[s]) if hits[0].sensor_ids is not None else s)
            gts.append(int(hits[0].gt[s]) if hits[0].gt is not None else -1)
        if not pts:
            return 0
        ids = self.map.add_contacts(np.array(pts), np.array(nrm), np.array(frc), t, np.array(sid), self.arm,
                                    np.array(gts))  # fmt: skip
        n = int(sum(1 for i in ids if i >= 0))
        if self.object_id is None:
            for i in ids:
                if i >= 0:
                    self.object_id = i
                    break
        self.n_contacts += n
        return n

    def _finish_probe(self, t, outcome: str, tcp, n_contacts: int = 0):
        p = self.probe
        if p is not None and outcome in ("unreachable", "blocked"):
            self.failed_aims.append(p.aim.copy())
        self.log.append({
            "t": float(t), "probe": self.n_probes, "kind": None if p is None else p.kind, "outcome": outcome,
            "start": None if p is None else [float(v) for v in p.start],
            "direction": None if p is None else [float(v) for v in p.direction],
            "tcp": [float(v) for v in tcp], "contacts": n_contacts, "score": None if p is None else p.score,
        })  # fmt: skip

    # ------------------------------------------------------------------------------------------------------
    # probe planning
    # ------------------------------------------------------------------------------------------------------

    def _next_probe(self, tcp) -> Probe | None:
        cfg = self.cfg
        if self.n_probes >= cfg.max_probes:
            return None
        obj = self.target_object()
        if obj is None:
            return self._search_probe()
        obj.fit()
        if obj.num_contacts < cfg.init_contacts:
            p = self._init_probe(obj)
            if p is not None:
                return p
        if cfg.strategy == "systematic":
            return self._systematic_probe(obj)
        return self._active_probe(obj)

    def _search_probe(self) -> Probe | None:
        cfg = self.cfg
        if self.search_queue is None:
            cx, cy = cfg.region_center
            hx, hy = cfg.region_half
            offsets = [(0, 0), (0, 0.6), (0, -0.6), (0.9, 0), (0.9, 0.6), (0.9, -0.6), (0, 1.2), (0, -1.2),
                       (-0.6, 0), (0.9, 1.2), (0.9, -1.2)]  # fmt: skip
            self.search_queue = [np.array([cx + ox * hx, cy + oy * hy, cfg.table_z + cfg.table_clearance + 0.004])
                                 for ox, oy in offsets]  # fmt: skip
        if not self.search_queue:
            self.status = "nothing found in the search region"
            return None
        goal = self.search_queue.pop(0)
        d = direction(cfg.search_elevation_deg, 0.0)
        length = (cfg.search_height - (goal[2] - cfg.table_z)) / math.sin(math.radians(cfg.search_elevation_deg))
        start = goal - d * length
        return Probe("search", start, d, length, goal, cfg.search_speed)

    def _aimed_probe(self, kind: str, aim: np.ndarray, d: np.ndarray, depth: float, score: float = 0.0) -> Probe:
        """Probe along ``d`` expected to meet the surface around ``aim``; it may travel ``depth`` past it."""
        cfg = self.cfg
        start = aim - d * cfg.standoff
        floor = cfg.table_z + cfg.table_clearance + 0.012
        if start[2] < floor:  # keep the start above the table: slide it back (up) along the ray
            start = aim - d * ((floor - aim[2]) / max(-d[2], 1e-3))
        travel = float(np.linalg.norm(aim - start)) + depth
        return Probe(kind, start, d, travel, aim, cfg.probe_speed, score)

    def _init_probe(self, obj: ObjectModel) -> Probe | None:
        if self.init_queue is None:
            self.init_queue = [(55, 0), (40, -20), (40, 20), (30, 0), (65, -25), (65, 25), (45, 0), (30, 15),
                               (30, -15)]  # fmt: skip
        while self.init_queue:
            el, az = self.init_queue.pop(0)
            d = direction(el, az)
            if not self.cfg.cone.contains(d, tol_deg=0.5):
                d = self.cfg.cone.clip(d)
            c = obj.center_estimate()
            r = obj.size_estimate()
            return self._aimed_probe("init", c - d * r, d, r + self.cfg.overshoot)
        return None

    def _systematic_probe(self, obj: ObjectModel) -> Probe | None:
        cfg = self.cfg
        if self.systematic_queue is None:
            q = []
            for el in (62.0, 45.0, 30.0):
                for az in (-25.0, 0.0, 25.0):
                    for u, v in ((0.0, 0.0), (0.55, 0.0), (-0.55, 0.0), (0.0, 0.55), (0.0, -0.55)):
                        q.append((el, az, u, v))
            self.systematic_queue = q
        while self.systematic_queue:
            el, az, u, v = self.systematic_queue.pop(0)
            d = direction(el, az)
            c, r = obj.center_estimate(), obj.size_estimate()
            e1, e2 = perpendicular_basis(d)
            aim = c + (u * e1 + v * e2) * r - d * r * math.sqrt(max(1.0 - u * u - v * v, 0.0))
            if aim[2] < cfg.table_z + cfg.table_clearance + 0.002:
                continue
            return self._aimed_probe("systematic", aim, d, r + cfg.overshoot)
        return None

    def _active_probe(self, obj: ObjectModel) -> Probe | None:
        """Next-best touch: the most uncertain reachable point of the implicit surface (see module doc)."""
        cfg = self.cfg
        if obj.gpis is None:
            return self._systematic_probe(obj)
        c, r = obj.center_estimate(), obj.size_estimate()
        dirs = cfg.cone.grid(cfg.candidate_elevations, cfg.candidate_azimuths)
        k = cfg.candidate_offsets
        grid = np.linspace(-1.25, 1.25, k)
        origins, ray_dirs = [], []
        reach = r + 0.06
        for d in dirs:
            e1, e2 = perpendicular_basis(d)
            for u in grid:
                for v in grid:
                    if u * u + v * v > 1.6:
                        continue
                    origins.append(c + (u * e1 + v * e2) * r - d * reach)
                    ray_dirs.append(d)
        origins, ray_dirs = np.array(origins), np.array(ray_dirs)
        # cast in the object frame (the GPIS lives there)
        res = obj.gpis.cast_rays(obj.to_obj(origins), obj.dir_to_obj(ray_dirs), t_max=reach + 2 * r, step=0.002)
        point = obj.to_env(res["point"])
        std = res["std"]
        hit = res["hit"] & res["outside_start"]
        _, _, grad = obj.predict_env(point, var=False, grad=True)
        normal = unit(grad)
        incidence = -(normal * ray_dirs).sum(1)
        P_env = obj.points_env()
        nearest = np.min(np.linalg.norm(point[:, None, :] - P_env[None, :, :], axis=-1), axis=1)
        novelty = np.clip(nearest / 0.012, 0.0, 1.0)
        # rays that cross the surface: weight by how squarely the fingertip meets it; rays that only pass near the
        # predicted surface (no crossing) ask "is there more object here?" and are worth a bit less; rays far
        # from the predicted surface are not candidates
        near_miss = ~hit & (res["mu"] < 0.006)
        weight = np.where(hit, np.clip((incidence - 0.25) / 0.6, 0.0, 1.0), np.where(near_miss, 0.6, 0.0))
        score = std * novelty * weight
        floor_ok = point[:, 2] > cfg.table_z + cfg.table_clearance + 0.002
        score = np.where(floor_ok, score, 0.0)
        for fa in self.failed_aims:
            score = np.where(np.linalg.norm(point - fa, axis=1) < 0.008, 0.0, score)
        for ma in self.missed_aims:  # nothing was there last time: look elsewhere first
            score = np.where(np.linalg.norm(point - ma, axis=1) < 0.012, 0.2 * score, score)
        best = int(np.argmax(score))
        self.last_best_std = float(std[best])
        if score[best] <= 0.0 or (std[best] < cfg.stop_std and hit[best]):
            self.status = f"converged (surface std {std[best] * 1000:.1f} mm)"
            return None
        if std[best] * novelty[best] < cfg.stop_std:
            self.status = f"converged (surface std {std[best] * 1000:.1f} mm)"
            return None
        return self._aimed_probe("active", point[best], ray_dirs[best], cfg.overshoot, float(score[best]))
