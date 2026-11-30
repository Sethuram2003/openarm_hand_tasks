# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hold, turn and feel: the two-hand in-hand tactile exploration on the Isaac Lab environment.

All environments run the same choreography in lockstep (the script runs one). Every control step:

1. **Sense** (:meth:`TactileInHandSkill.sense`). Each of the ten fingertip pads becomes a Wuji Hand 2.2 reading. The
   simulated contact is spread over the pad's sensing points (a force vector per point, as in
   ``wuji_msgs/FingertipTactile``) and decoded back like a real reading, into centre of pressure, surface normal and
   force (:mod:`openarm_hand_tasks.tactile.hand22`). Pad poses come from forward kinematics (the simulator's link
   poses). Both wrist IMUs are read as they are.
2. **Map**. Decoded contacts of both hands go into a tactile map kept in the *object frame*, together with the pad
   axes as free space (the pads' insides, where the object cannot be). The object frame is the holding hand's mount
   frame, centred on the grasp. The object moves rigidly with the holding hand, so the map stays put while the wrist
   turns it, and the left hand's touches from every side fall on one model. When touch or IMU suggests the object
   slipped in the hand, new touches are held back. They are registered to the model (a 6-DoF rigid motion,
   Gauss-Newton on the implicit surface) once the hand is still again, which corrects the object's pose in the hand
   (tactile SLAM).
3. **Act** (:meth:`act`). The choreography runs as a generator. First the pick-up (scripted guarded grasp, or the
   trained policy) and carrying the object to the presentation pose. Then for each wrist turn: turn, settle (IMU
   still), weigh (fingertip forces against the IMU's gravity), and feel with the left hand from a few directions
   (go round to a standoff, approach until a pad touches, close all five fingers until each pad touches, release,
   back off).
4. **Show**. The live 3D view in its own window (:mod:`openarm_hand_tasks.tactile.live_view`) shows contacts per
   finger, the implicit surface coloured by uncertainty, the recognised shape and "up" from the IMU, plus fingertip
   force and IMU traces. Optional viewer markers show the contacts on the real object and the model floating next to
   it.

The map never sees the true object pose; :meth:`finish` uses it only to score the result.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from isaaclab.utils.math import matrix_from_quat

from openarm_hand_tasks.tactile import GPISConfig, MapConfig, TactileMap
from openarm_hand_tasks.tactile.evaluation import quat_xyzw_to_matrix
from openarm_hand_tasks.tactile.hand22 import ImuMonitor, decode_fingertip, simulate_fingertip, wuji22_pad_model
from openarm_hand_tasks.tactile.live_view import NullView, make_live_view

from . import layout as L
from .mdp.sensors import body_id, imu_pose_w, joint_ids, mount_pose_w, read_imu, read_pads

SIDES = ("right", "left")
PAD_NAMES = ("thumb", "index", "middle", "ring", "pinky")
GRAVITY = 9.81
MAP_FORCE = 0.08
"""N: decoded normal force from which a pad reading becomes a map contact."""
NEW_CONTACT_DISTANCE = 0.002
"""A pad's contact is added again only after it moved this far on the object (object frame)."""
SLIP_COP_SHIFT = 0.003
"""A holding pad whose centre of pressure moved this far on the pad (or that lost contact) suggests slip."""
SLIP_FRICTION_RATIO = 0.8
"""Tangential / normal force on a holding pad above this (friction coefficient about 1) means incipient slip."""
REGISTRATION_PRIOR_STD = (0.01, math.radians(10.0))
"""Prior std of the object's motion in the hand between registrations: translation [m], rotation [rad]."""
SLIP_STEPS = 5
"""Touch evidence of slip has to last this many control steps (0.1 s), so sensor noise does not count."""


# ----------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------


def _exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, dtype=float) / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * K @ K


def _log(R: np.ndarray) -> np.ndarray:
    th = math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:
        A = (R + np.eye(3)) / 2.0
        k = A[:, int(np.argmax(np.diag(A)))]
        return th * k / np.linalg.norm(k)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * v / (2.0 * math.sin(th))


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    return R0 @ _exp(s * _log(R0.T @ R1))


def _ease(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def _hand_vec(posture: dict[str, float]) -> np.ndarray:
    return np.array([posture[name] for name in L.HAND_JOINT_NAMES])


def register_rigid(predict, points: np.ndarray, center: np.ndarray, normals: np.ndarray | None = None,
                   measurement_std: float = 0.0012, normal_std: float = 0.25,
                   prior_std=REGISTRATION_PRIOR_STD, iterations: int = 15):  # fmt: skip
    """Small rigid motion B (rotation about ``center``, then translation) that puts ``points`` on the model surface.

    ``predict(x, grad) -> (signed distance (M,), gradient (M, 3) or None)`` is the model's implicit surface. Minimises
    the squared distances of ``B(p)`` to the surface and, with ``normals``, the misalignment of the turned measured
    normals with the surface normals there (which keeps touches near an edge on their own face), with a small-motion
    prior (Gauss-Newton, numeric Jacobian). Returns ``(R, t, before, after)``: the motion as ``x -> R x + t`` and the
    largest absolute distance before and after [m].
    """
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    Nm = None if normals is None else np.asarray(normals, dtype=float).reshape(-1, 3)
    c = np.asarray(center, dtype=float)
    sig = np.array([prior_std[0]] * 3 + [prior_std[1]] * 3)

    def residual(d: np.ndarray) -> np.ndarray:
        R = _exp(d[3:])
        x = (P - c) @ R.T + c + d[:3]
        mu, g = predict(x, Nm is not None)
        parts = [mu / measurement_std]
        if Nm is not None:
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            parts.append(((Nm @ R.T) - g).ravel() / normal_std)
        parts.append(d / sig)
        return np.concatenate(parts)

    d = np.zeros(6)
    before = float(np.max(np.abs(predict(P, False)[0])))
    for _ in range(iterations):
        r0 = residual(d)
        J = np.zeros((len(r0), 6))
        for k in range(6):
            dk = d.copy()
            dk[k] += 1e-4
            J[:, k] = (residual(dk) - r0) / 1e-4
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        d = d + step
        if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:]) < 1e-4:
            break
    R = _exp(d[3:])
    after = float(np.max(np.abs(predict((P - c) @ R.T + c + d[:3], False)[0])))
    return R, c + d[:3] - R @ c, before, after


class ArmIK:
    """Damped-least-squares IK of one arm's hand mount, one step per control step (Isaac Lab's differential IK),
    with the arm's redundancy pulled towards a posture (null space) and the joint limits respected."""

    def __init__(self, env, side: str, damping: float = 0.05, rot_weight: float = 0.3, posture_gain: float = 0.2,
                 max_step: float = 0.04, max_position_error: float = 0.03):  # fmt: skip
        self.env, self.side = env, side
        self.robot = env.scene["robot"]
        self.ids = joint_ids(env, side, "arm")
        self.body = body_id(env, side, "mount")
        self.jac_body = self.body - 1 if self.robot.is_fixed_base else self.body
        self.jac_cols = [j + self.robot.num_base_dofs for j in self.ids]
        self.damping, self.posture_gain = damping, posture_gain
        self.max_step, self.max_position_error = max_step, max_position_error
        dev = env.device
        self.weights = torch.tensor([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], device=dev)
        self.eye6 = torch.eye(6, device=dev)
        self.eye7 = torch.eye(len(self.ids), device=dev)
        self.posture = self.robot.data.default_joint_pos.torch[:, self.ids].clone()

    def set_posture(self, values) -> None:
        self.posture = torch.tensor(values, dtype=torch.float32, device=self.env.device).expand_as(self.posture)

    def solve(self, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Joint targets (N, 7) one step towards the mount pose (``pos`` (N, 3) env frame, ``rot`` (N, 3, 3))."""
        data = self.robot.data
        q = data.joint_pos.torch[:, self.ids]
        p = data.body_pos_w.torch[:, self.body] - self.env.scene.env_origins
        R = matrix_from_quat(data.body_quat_w.torch[:, self.body])
        J = data.body_link_jacobian_w.torch[:, self.jac_body][:, :, self.jac_cols]  # (N, 6, 7), world axes
        e_p = pos - p
        e_p = e_p * torch.clamp(self.max_position_error / e_p.norm(dim=-1, keepdim=True).clamp_min(1e-9), max=1.0)
        e_r = 0.5 * torch.linalg.cross(R, rot, dim=1).sum(dim=-1)  # sum_i R_i x R*_i: axis * sin(angle)
        e = torch.cat([e_p, e_r], dim=-1) * self.weights
        Jw = J * self.weights[None, :, None]
        pinv = Jw.transpose(1, 2) @ torch.linalg.inv(Jw @ Jw.transpose(1, 2) + self.damping**2 * self.eye6)
        dq = (pinv @ e[:, :, None])[:, :, 0]
        dq = dq + ((self.eye7 - pinv @ Jw) @ (self.posture_gain * (self.posture - q))[:, :, None])[:, :, 0]
        dq = dq * torch.clamp(self.max_step / dq.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9), max=1.0)
        lim = data.soft_joint_pos_limits.torch[:, self.ids]
        return torch.clamp(q + dq, lim[..., 0], lim[..., 1])


class GuardedClose:
    """Close the fingers of a hand from an open towards a closed posture; each finger stops where its pad first
    feels the object and then presses ``extra`` further (a fraction of its open-to-closed path)."""

    def __init__(self, num_envs: int, open_q: np.ndarray, closed_q: np.ndarray, steps: int, touch_force: float,
                 extra: float, fingers=(0, 1, 2, 3, 4), max_s: float = 1.3, start: float = 0.0):  # fmt: skip
        self.open, self.delta = np.asarray(open_q, float), np.asarray(closed_q, float) - np.asarray(open_q, float)
        self.rate = 1.0 / max(steps, 1)
        self.touch_force, self.max_s = touch_force, max_s
        self.active = np.zeros(5, dtype=bool)
        self.active[list(fingers)] = True
        self.s = np.full((num_envs, 5), float(start))
        self.stopped = np.zeros((num_envs, 5), dtype=bool)
        self.s_touch = np.zeros((num_envs, 5))
        self.extra = np.full((num_envs, 5), float(extra))

    def step(self, force: np.ndarray) -> np.ndarray:
        newly = (np.asarray(force) > self.touch_force) & ~self.stopped & self.active
        self.s_touch[newly] = self.s[newly]
        self.stopped |= newly
        move = self.active & ~self.stopped & (self.s < self.max_s)
        self.s = np.where(move, np.minimum(self.s + self.rate, self.max_s), self.s)
        return self.q()

    def q(self) -> np.ndarray:
        s = np.where(self.stopped, self.s_touch + self.extra, self.s)
        return self.open[None] + np.repeat(s, 4, axis=1) * self.delta[None]

    @property
    def done(self) -> np.ndarray:
        """(N,) every moving finger touched or closed fully."""
        return np.all(self.stopped | (self.s >= self.max_s) | ~self.active, axis=1)


# ----------------------------------------------------------------------------------------------------------------
# the skill
# ----------------------------------------------------------------------------------------------------------------


class TactileInHandSkill:
    """Runs the hold-turn-feel exploration on a ``ManagerBasedRLEnv`` of the in-hand task (see module doc)."""

    def __init__(
        self,
        env,
        pickup: str = "scripted",
        policy_path: str | None = None,
        feels_per_turn: int = 2,
        turns=None,
        noise_std: float = 0.004,
        pad_layout: tuple[int, int, int] = (4, 4, 4),
        live: str = "auto",
        markers: bool = True,
        map_device: str = "cpu",
        refit_period: float = 1.0,
        view_period: float = 0.25,
        seed: int = 0,
        verbose: bool = True,
    ):
        self.env = env
        self.N = env.num_envs
        self.dev = env.device
        self.dt = env.step_dt
        self.t = 0.0
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.start_in_hand = bool(getattr(env.cfg, "start_in_hand", True))
        self.kind = getattr(env.cfg, "object_kind", "cube")  # for scoring only
        self.pickup = pickup
        self.feels_per_turn = feels_per_turn
        self.turns = tuple(turns) if turns is not None else L.PRESENT_TURNS
        self.refit_period, self.view_period = refit_period, view_period
        # action layout
        am = env.action_manager
        self.slices, start = {}, 0
        for name, dim in zip(am.active_terms, am.action_term_dim, strict=True):
            self.slices[name] = slice(start, start + dim)
            start += dim
        self.action_dim = start
        for name in ("right_arm", "right_hand", "left_arm", "left_hand"):
            if name not in self.slices:
                raise ValueError(f"The environment has no '{name}' action term; is this a TactileInHand task?")
        self.arm_scale = float(env.cfg.actions.right_arm.scale)
        self.hand_scale = float(env.cfg.actions.right_hand.scale)
        robot = env.scene["robot"]
        self.robot = robot
        self.ids = {(s, part): joint_ids(env, s, part) for s in SIDES for part in ("arm", "hand")}
        default = robot.data.default_joint_pos.torch
        self.default = {key: default[:, ids].clone() for key, ids in self.ids.items()}
        lim = robot.data.soft_joint_pos_limits.torch
        self.limits = {key: lim[:, ids].clone() for key, ids in self.ids.items()}
        self.ik = {s: ArmIK(env, s) for s in SIDES}
        self.ik["right"].set_posture(L.RIGHT_PRESENT_ARM if self.start_in_hand else L.RIGHT_PREGRASP_ARM)
        self.ik["left"].set_posture(L.LEFT_HOME_ARM)
        # policy (pick-up)
        self.policy = None
        if pickup == "policy":
            if not policy_path:
                raise ValueError("--pickup policy needs --policy <run>/exported/policy.pt")
            self.policy = torch.jit.load(policy_path, map_location=self.dev)
            self.policy.eval()
        self.last_policy_action = torch.zeros(self.N, self.slices["right_arm"].stop - self.slices["right_arm"].start
                                              + self.slices["right_hand"].stop - self.slices["right_hand"].start,
                                              device=self.dev)  # fmt: skip
        # Hand 2.2 pads
        self.pads = {s: [wuji22_pad_model(name, *pad_layout, side=s) for name in PAD_NAMES] for s in SIDES}
        self.pad_axis_points = {s: [np.stack([m.a, 0.5 * (m.a + m.b), m.b]) for m in self.pads[s]] for s in SIDES}
        self.c_hold = np.asarray(L.GRASP_CENTER_MOUNT["cube"], dtype=float)
        self.c_feel = L.left_grasp_center_mount("cube")
        # outputs
        self.view = make_live_view(live, app_id="tactile_inhand") if live != "none" else NullView()
        self.markers = None
        if markers:
            from .visualization import InHandMarkers

            self.markers = InHandMarkers(env.scene.env_origins.cpu().numpy())
        self.wall_start = time.time()
        self._new_episode()

    # ------------------------------------------------------------------------------------------------------------
    # episode state
    # ------------------------------------------------------------------------------------------------------------

    def _new_episode(self) -> None:
        N = self.N
        cfg = MapConfig(table_z=None, max_object_size=0.12, cluster_radius=0.08, merge_distance=0.0015,
                        min_contacts_shape=10, mesh_resolution=0.003, gpis=GPISConfig(device="cpu"))  # fmt: skip
        self.maps = [TactileMap(cfg) for _ in range(N)]
        self.A_R = np.tile(np.eye(3), (N, 1, 1))
        """Object frame correction (rotation) after in-hand slip: x_obj = A_R x_hand + A_t."""
        self.A_t = np.zeros((N, 3))
        self.imu = {s: [ImuMonitor() for _ in range(N)] for s in SIDES}
        self.last_recorded = {(s, f): [None] * N for s in SIDES for f in range(5)}
        self.slip_pending = np.zeros(N, dtype=bool)
        self.pending: list[list[tuple]] = [[] for _ in range(N)]
        self.slip_reference: list[dict | None] = [None] * N
        self.slip_votes = np.zeros(N, dtype=int)
        self.cop_smooth = np.zeros((N, 5, 3))
        self.jolt_until = np.full(N, -1.0)
        self.moving = dict.fromkeys(SIDES, False)
        self.mapping = self.start_in_hand
        self.grip: np.ndarray | None = None
        self.grip_extra = np.zeros((N, 5))
        self.mass_estimates: list[list[float]] = [[] for _ in range(N)]
        self.events: list[dict] = []
        self.phase = "start"
        self.done = False
        self.failed = False
        self.reset_seen = False
        self.state: dict | None = None
        self.target = {
            "right_arm": ("joints", self._arm_now("right")),
            "right_hand": self._hand_now("right"),
            "left_arm": ("joints", self._arm_now("left")),
            "left_hand": self._hand_now("left"),
        }
        self._program = self._choreography()
        self._last_view = -1e9
        self._last_fit = -1e9
        self._fit_version = [-1] * N
        self._surface_obj = (np.zeros((0, 3)), np.zeros(0))
        self._step = 0
        self._gt_cache: list[dict | None] = [None] * N
        self._true_hand_pose: list[tuple | None] = [None] * N

    def _arm_now(self, side: str) -> np.ndarray:
        return self.robot.data.joint_pos.torch[:, self.ids[(side, "arm")]].cpu().numpy().copy()

    def _hand_now(self, side: str) -> np.ndarray:
        return self.robot.data.joint_pos.torch[:, self.ids[(side, "hand")]].cpu().numpy().copy()

    def log(self, message: str, **info) -> None:
        self.events.append({"t": round(self.t, 3), "phase": self.phase, "message": message, **info})
        self.view.text(f"[{self.t:6.2f}s] {message}")
        if self.verbose:
            print(f"[tactile-inhand {self.t:7.2f}s] {message}", flush=True)

    @property
    def finished(self) -> bool:
        return self.done or self.reset_seen

    # ------------------------------------------------------------------------------------------------------------
    # frames
    # ------------------------------------------------------------------------------------------------------------

    def to_obj(self, e: int, x_w: np.ndarray) -> np.ndarray:
        """World (env-frame) points -> object frame."""
        st = self.state["right"]
        x_h = (np.asarray(x_w) - st["mount_p"][e]) @ st["mount_R"][e] - self.c_hold
        return x_h @ self.A_R[e].T + self.A_t[e]

    def dir_to_obj(self, e: int, n_w: np.ndarray) -> np.ndarray:
        return np.asarray(n_w) @ self.state["right"]["mount_R"][e] @ self.A_R[e].T

    def obj_to_world(self, e: int, x_o: np.ndarray) -> np.ndarray:
        st = self.state["right"]
        x_h = (np.asarray(x_o) - self.A_t[e]) @ self.A_R[e] + self.c_hold
        return x_h @ st["mount_R"][e].T + st["mount_p"][e]

    def object_center_w(self, e: int) -> np.ndarray:
        """Where the object's centre is believed to be: the recognised shape's, else the grasp centre."""
        objs = [o for o in self.maps[e].objects if o.num_contacts]
        if objs and objs[0].shape is not None:
            return self.obj_to_world(e, objs[0].shape.center)
        return self.obj_to_world(e, np.zeros(3))

    # ------------------------------------------------------------------------------------------------------------
    # sensing
    # ------------------------------------------------------------------------------------------------------------

    def _read_pad(self, side: str, f: int, point_w, force_w, pos, R):
        model = self.pads[side][f]
        if np.all(np.isfinite(point_w)) and np.linalg.norm(force_w) > 1e-6:
            p = R.T @ (point_w - pos)
            fp = R.T @ force_w
            if fp @ model.surface_normal(p[None])[0] > 0.0:  # make it the force on the pad (pointing into it)
                fp = -fp
            reading = simulate_fingertip(model, p, fp, noise_std=self.noise_std, rng=self.rng)
        else:
            reading = simulate_fingertip(model, None, None, noise_std=self.noise_std, rng=self.rng)
        return reading, decode_fingertip(model, reading)

    def sense(self) -> dict:
        """Read both hands (pads through the Hand 2.2 model, IMUs, joints) and update the map and the monitors."""
        env, N = self.env, self.N
        state = {}
        for side in SIDES:
            pads = {k: v.cpu().numpy() for k, v in read_pads(env, side).items()}
            acc, gyro = (v.cpu().numpy() for v in read_imu(env, side))
            mp, mq = (v.cpu().numpy() for v in mount_pose_w(env, side))
            ip, iq = (v.cpu().numpy() for v in imu_pose_w(env, side))
            pad_R = quat_xyzw_to_matrix_batch(pads["quat"])
            s = {
                "mount_p": mp, "mount_R": quat_xyzw_to_matrix_batch(mq), "imu_R": quat_xyzw_to_matrix_batch(iq),
                "acc": acc, "gyro": gyro, "pad_p": pads["pos"], "pad_R": pad_R,
                "contact": np.zeros((N, 5), dtype=bool), "point": np.zeros((N, 5, 3)), "normal": np.zeros((N, 5, 3)),
                "force": np.zeros((N, 5)), "total": np.zeros((N, 5, 3)), "cop": np.zeros((N, 5, 3)),
                "ratio": np.zeros((N, 5)), "point_forces": [[None] * 5 for _ in range(N)],
            }  # fmt: skip
            for e in range(N):
                for f in range(5):
                    reading, c = self._read_pad(side, f, pads["point"][e, f], pads["force"][e, f], pads["pos"][e, f],
                                                pad_R[e, f])  # fmt: skip
                    Rp = pad_R[e, f]
                    s["point_forces"][e][f] = reading.point_forces
                    s["total"][e, f] = Rp @ reading.total_force
                    if c.in_contact:
                        s["contact"][e, f] = True
                        s["cop"][e, f] = c.point
                        s["point"][e, f] = pads["pos"][e, f] + Rp @ c.point
                        s["normal"][e, f] = Rp @ c.normal
                        s["force"][e, f] = c.force
                        tangential = reading.total_force - (reading.total_force @ c.normal) * c.normal
                        s["ratio"][e, f] = float(np.linalg.norm(tangential)) / max(c.force, 1e-6)
                self.imu[side][e].update(self.t, acc[e], gyro[e])
            state[side] = s
        self.state = state
        self._track_truth()
        if self.mapping:
            self._watch_slip()
            self._update_map()
        self._step += 1
        return state

    def _track_truth(self) -> None:
        """True object pose in the hand frame (evaluation only: never used by the map or the choreography)."""
        obj = self.env.scene["object"].data
        pos = (obj.root_pos_w.torch - self.env.scene.env_origins).cpu().numpy()
        quat = obj.root_quat_w.torch.cpu().numpy()
        st = self.state["right"]
        for e in range(self.N):
            Rm, pm = st["mount_R"][e], st["mount_p"][e]
            c_h = Rm.T @ (pos[e] - pm) - self.c_hold
            R_h = Rm.T @ quat_xyzw_to_matrix(quat[e])
            self._true_hand_pose[e] = (c_h, R_h)

    # ------------------------------------------------------------------------------------------------------------
    # map
    # ------------------------------------------------------------------------------------------------------------

    def _update_map(self) -> None:
        for e in range(self.N):
            for hand, side in enumerate(SIDES):
                st = self.state[side]
                P, Nn, F, labels = [], [], [], []
                for f in range(5):
                    if not st["contact"][e, f] or st["force"][e, f] < MAP_FORCE:
                        continue
                    p_o = self.to_obj(e, st["point"][e, f])
                    last = self.last_recorded[(side, f)][e]
                    if last is not None and np.linalg.norm(p_o - last) < NEW_CONTACT_DISTANCE:
                        continue
                    self.last_recorded[(side, f)][e] = p_o
                    P.append(p_o)
                    Nn.append(self.dir_to_obj(e, st["normal"][e, f]))
                    F.append(st["force"][e, f])
                    labels.append(5 * hand + f)
                if not P:
                    continue
                if not self.slip_pending[e] and hand == 1 and self._contradicts_model(e, np.array(P)):
                    self.slip_pending[e] = True
                    self.log("new touches contradict the model where it is well known: the object may have moved"
                             " in the hand", env=e)  # fmt: skip
                if self.slip_pending[e]:  # the object may be moving in the hand: register these first
                    self.pending[e].append((np.array(P), np.array(Nn), np.array(F), np.array(labels), hand, self.t))
                else:
                    self.maps[e].add_contacts(np.array(P), np.array(Nn), np.array(F), self.t, sensors=np.array(labels),
                                              arm=hand)  # fmt: skip
            if self._step % 5 == 0 and not self.slip_pending[e]:  # free space: the inside of every pad
                free = []
                for side in SIDES:
                    st = self.state[side]
                    for f in range(5):
                        free.append(self.pad_axis_points[side][f] @ st["pad_R"][e, f].T + st["pad_p"][e, f])
                self.maps[e].add_free(self.to_obj(e, np.concatenate(free)))

    def _watch_slip(self) -> None:
        """Watch the holding pads for slip.

        * Incipient slip: tangential force near the friction limit on a firmly loaded pad tightens the grip.
        * Slip: a holding pad lost its contact, or its (smoothed) centre of pressure moved on the pad, for
          ``SLIP_STEPS`` steps in a row. The object may then have moved in the hand.
        * A jolt at the holding wrist (IMU) while the arm is meant to be still and the left hand does not touch
          only corroborates: it lowers the centre-of-pressure threshold for half a second.
        """
        st, left = self.state["right"], self.state["left"]
        for e in range(self.N):
            c = st["contact"][e]
            self.cop_smooth[e] = np.where(c[:, None], 0.7 * self.cop_smooth[e] + 0.3 * st["cop"][e], self.cop_smooth[e])
            ref = self.slip_reference[e]
            if ref is None or self.slip_pending[e]:
                continue
            held = ref["contact"]
            if self.grip is not None:
                firm = held & c & (st["force"][e] > 0.3)
                tight = firm & (st["ratio"][e] > SLIP_FRICTION_RATIO) & (self.grip_extra[e] < 0.3)
                if tight.any():
                    self.grip_extra[e, tight] += 0.05
                    self._apply_grip()
                    self.log("incipient slip on " + ", ".join(PAD_NAMES[f] for f in np.flatnonzero(tight)) +
                             ": tighter grip", env=e)  # fmt: skip
            events = self.imu["right"][e].events
            if events and events[-1][0] >= self.t - 1e-9 and not self.moving["right"] and not left["contact"][e].any():
                self.jolt_until[e] = self.t + 0.5
            shift = SLIP_COP_SHIFT * (0.5 if self.t <= self.jolt_until[e] else 1.0)
            lost = held & ~c
            moved = held & c & (np.linalg.norm(self.cop_smooth[e] - ref["cop"], axis=-1) > shift)
            self.slip_votes[e] = self.slip_votes[e] + 1 if (lost.any() or moved.any()) else 0
            if self.slip_votes[e] >= SLIP_STEPS:
                why = "lost contact" if lost.any() else "contact moved on the pad"
                fingers = ", ".join(PAD_NAMES[f] for f in np.flatnonzero(lost | moved))
                self.slip_pending[e] = True
                self.slip_votes[e] = 0
                self.log(f"possible slip ({fingers}: {why}); new touches wait for registration", env=e)

    def _contradicts_model(self, e: int, P: np.ndarray, sure_std: float = 0.0025, off: float = 0.0025) -> bool:
        """Touches that lie off the model's surface where the model is already sure (the map's motion evidence)."""
        obj = self._object(e)
        if obj is None or obj.num_contacts < 12 or obj.gpis is None:
            return False
        mu, var, _ = obj.predict_env(P)
        sure = np.sqrt(var) < sure_std
        return int((sure & (np.abs(mu) > off)).sum()) >= 2 or bool((sure & (np.abs(mu) > 1.6 * off)).any())

    def _register_pending(self, e: int) -> None:
        """Align the touches made while the object may have moved with the model; correct the object frame."""
        tmap = self.maps[e]
        objs = [o for o in tmap.objects if o.num_contacts >= 12]
        batches = self.pending[e]
        self.pending[e] = []
        self.slip_pending[e] = False
        if not batches:
            return
        if objs:
            obj = objs[0]
            obj.fit()
            if obj.gpis is not None:
                P = np.concatenate([b[0] for b in batches])
                mu, var, _ = obj.predict_env(P)
                sure = np.sqrt(var) < 0.0035  # only where the model is already known well
                evidence = int(sure.sum()) >= 3 and float(np.max(np.abs(mu[sure]), initial=0.0)) > 0.0025

                def predict(x, grad):
                    mu_x, _, g_x = obj.predict_env(x, var=False, grad=grad)
                    return mu_x, g_x

                before = after = float(np.max(np.abs(mu[sure]), initial=0.0))
                R, t, moved = np.eye(3), np.zeros(3), False
                if evidence:
                    # positions only: the decoded normals (5-20 deg off near edges) did not make it more accurate
                    R, t, before, after = register_rigid(predict, P[sure], obj.center_estimate())
                    moved = np.linalg.norm(t) > 0.001 or np.linalg.norm(_log(R)) > math.radians(1.0)
                if moved and after < 0.5 * before and after < 0.003:
                    self.A_R[e] = R @ self.A_R[e]
                    self.A_t[e] = R @ self.A_t[e] + t
                    batches = [(b[0] @ R.T + t, b[1] @ R.T, *b[2:]) for b in batches]
                    for key in self.last_recorded:
                        if self.last_recorded[key][e] is not None:
                            self.last_recorded[key][e] = self.last_recorded[key][e] @ R.T + t
                    self.log(f"slip registered: object moved {np.linalg.norm(t) * 1000:.1f} mm,"
                             f" {math.degrees(np.linalg.norm(_log(R))):.1f} deg in the hand (residual"
                             f" {before * 1000:.1f} -> {after * 1000:.1f} mm)", env=e)  # fmt: skip
                else:
                    self.log(f"no slip found (residual {before * 1000:.1f} mm): touches kept as they are", env=e)
        for P, Nn, F, labels, hand, t_b in batches:
            tmap.add_contacts(P, Nn, F, t_b, sensors=labels, arm=hand)

    # ------------------------------------------------------------------------------------------------------------
    # acting
    # ------------------------------------------------------------------------------------------------------------

    def act(self, obs: dict | None = None) -> torch.Tensor:
        """Advance the choreography one control step and return the environment action."""
        if self.state is None:
            self.sense()
        next(self._program)
        a = torch.zeros(self.N, self.action_dim, device=self.dev)
        data = self.robot.data
        # right arm and hand: relative joint targets (the pick-up policy's own action terms)
        ra, rh = self.slices["right_arm"], self.slices["right_hand"]
        if self.target["right_arm"][0] == "policy":
            if obs is None:
                raise ValueError("the pick-up policy needs the observations: act(obs)")
            act = self.policy(obs["policy"])
            self.last_policy_action = act.clone()
            a[:, ra] = act[:, : ra.stop - ra.start]
            a[:, rh] = act[:, ra.stop - ra.start :]
        else:
            q = data.joint_pos.torch[:, self.ids[("right", "arm")]]
            a[:, ra] = (self._arm_target("right") - q) / self.arm_scale
            q = data.joint_pos.torch[:, self.ids[("right", "hand")]]
            a[:, rh] = (self._hand_target("right") - q) / self.hand_scale
        # left arm and hand: joint targets relative to the start pose
        a[:, self.slices["left_arm"]] = self._arm_target("left") - self.default[("left", "arm")]
        a[:, self.slices["left_hand"]] = self._hand_target("left") - self.default[("left", "hand")]
        return a

    def _arm_target(self, side: str) -> torch.Tensor:
        kind, *args = self.target[f"{side}_arm"]
        if kind == "pose":
            pos = torch.as_tensor(args[0], dtype=torch.float32, device=self.dev)
            rot = torch.as_tensor(args[1], dtype=torch.float32, device=self.dev)
            return self.ik[side].solve(pos, rot)
        q = self.robot.data.joint_pos.torch[:, self.ids[(side, "arm")]]
        q_des = torch.as_tensor(args[0], dtype=torch.float32, device=self.dev)
        step = self.ik[side].max_step
        lim = self.limits[(side, "arm")]
        return torch.clamp(q + torch.clamp(q_des - q, -step, step), lim[..., 0], lim[..., 1])

    def _hand_target(self, side: str) -> torch.Tensor:
        q_des = torch.as_tensor(self.target[f"{side}_hand"], dtype=torch.float32, device=self.dev)
        lim = self.limits[(side, "hand")]
        return torch.clamp(q_des, lim[..., 0], lim[..., 1])

    def after_step(self, dones: np.ndarray | None = None) -> None:
        """Advance time, notice resets, refresh the live view."""
        self.t += self.dt
        if dones is not None and np.any(dones):
            self.reset_seen = True
            self.log("the environment reset (object dropped or time out): stopping")
            return
        if self.t - self._last_view >= self.view_period:
            self._last_view = self.t
            self._show()

    # ------------------------------------------------------------------------------------------------------------
    # choreography (one control step per yield)
    # ------------------------------------------------------------------------------------------------------------

    def steps(self, seconds: float) -> int:
        return max(1, int(round(seconds / self.dt)))

    def _pose_now(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        st = self.state[side]
        return st["mount_p"].copy(), st["mount_R"].copy()

    def _hold_pose(self, side: str) -> None:
        p, R = self._pose_now(side)
        self.target[f"{side}_arm"] = ("pose", p, R)

    def _wait(self, seconds: float):
        for _ in range(self.steps(seconds)):
            yield

    def _move(self, side: str, goal_p: np.ndarray, goal_R: np.ndarray, seconds: float, guard=None):
        """Mount of ``side`` to a pose along a straight line, orientation interpolated; stops early when ``guard()``
        becomes true (and holds the pose reached)."""
        p0, R0 = self._pose_now(side)
        goal_p = np.broadcast_to(goal_p, p0.shape)
        goal_R = np.broadcast_to(goal_R, R0.shape)
        n = self.steps(seconds)
        self.moving[side] = True
        try:
            for i in range(1, n + 1):
                s = _ease(i / n)
                p = p0 + s * (goal_p - p0)
                R = np.stack([_slerp(R0[e], goal_R[e], s) for e in range(self.N)])
                self.target[f"{side}_arm"] = ("pose", p, R)
                yield
                if guard is not None and guard():
                    self._hold_pose(side)
                    return True
            for _ in range(self.steps(0.2)):  # let the arm catch up with the end of the path
                yield
        finally:
            self.moving[side] = False
        return False

    def _move_joints(self, side: str, part: str, goal: np.ndarray, seconds: float):
        key = f"{side}_{part}"
        q0 = self._arm_now(side) if part == "arm" else self._hand_now(side)
        goal = np.broadcast_to(goal, q0.shape)
        n = self.steps(seconds)
        for i in range(1, n + 1):
            q = q0 + _ease(i / n) * (goal - q0)
            self.target[key] = ("joints", q) if part == "arm" else q
            yield

    def _set_grip(self, grip: np.ndarray) -> None:
        self.grip = np.asarray(grip, dtype=float)
        self._apply_grip()

    def _apply_grip(self) -> None:
        open_q = _hand_vec(L.OPEN_POSTURE)
        extra = np.repeat(self.grip_extra, 4, axis=1)
        self.target["right_hand"] = self.grip + extra * (self.grip - open_q[None])

    def _held(self, e: int | None = None) -> np.ndarray:
        """Thumb pad and at least one finger pad touch the object."""
        c = self.state["right"]["contact"]
        held = c[:, 0] & c[:, 1:4].any(axis=1)
        return held if e is None else held[e]

    def _present_pose(self, roll: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
        R = L.present_rotation(roll, pitch)
        return np.asarray(L.PRESENT_POS) - R @ self.c_hold, R

    def _choreography(self):
        self.target["left_arm"] = ("joints", np.tile(L.LEFT_HOME_ARM if self.start_in_hand else L.LEFT_PARK_ARM,
                                                     (self.N, 1)))  # fmt: skip
        self.target["left_hand"] = np.tile(_hand_vec(L.FEEL_OPEN_POSTURE), (self.N, 1))
        if self.start_in_hand:
            self.phase = "grip"
            self._set_grip(self._hand_now("right"))  # hold where the fingers are, a little tighter
            self.grip_extra[:, :4] = L.SQUEEZE
            self._apply_grip()
            self._hold_pose("right")
            yield from self._wait(0.6)
            if not self._held().all():
                self.log("the object is not held at the start", held=self._held().tolist())
            self.mapping = True
        else:
            ok = yield from (self._pick_up_policy() if self.pickup == "policy" else self._pick_up_scripted())
            if not ok:
                self.failed = True
                self.done = True
                while True:
                    yield
            self.phase = "present"
            self.ik["right"].set_posture(L.RIGHT_PRESENT_ARM)
            p, R = self._present_pose(*self.turns[0])
            self.log("carry to the presentation pose")
            yield from self._move("right", p, R, 2.5)
            self.target["left_arm"] = ("joints", self._arm_now("left"))
            yield from self._move_joints("left", "arm", np.asarray(L.LEFT_HOME_ARM), 1.5)
        self.ik["right"].set_posture(L.RIGHT_PRESENT_ARM)
        for k, (roll, pitch) in enumerate(self.turns):
            self.phase = f"turn {k + 1}/{len(self.turns)}"
            self.log(f"turn the object: roll {roll} deg, pitch {pitch} deg")
            p, R = self._present_pose(roll, pitch)
            yield from self._move("right", p, R, 1.6)
            yield from self._settle()
            for j in range(self.feels_per_turn):
                name, u, roll_l = L.FEEL_POSES[(self.feels_per_turn * k + j) % len(L.FEEL_POSES)]
                yield from self._feel(name, np.asarray(u, dtype=float), roll_l, first=(j == 0))
            self.phase = f"turn {k + 1}/{len(self.turns)}: left hand home"
            yield from self._move_joints("left", "arm", np.asarray(L.LEFT_HOME_ARM), 1.2)
        self.phase = "done"
        self.log("exploration finished")
        self.done = True
        while True:
            yield

    def _pick_up_scripted(self):
        """Guarded grasp from above at the known spot (the hand does not know the exact place or the turn), lift."""
        self.phase = "pick-up"
        R = L.R_GRASP
        c = np.array([*L.OBJECT_TABLE_XY, L.TABLE_TOP_Z + 0.0275])  # between the cube's and the ball's centre
        p_grasp = c - R @ self.c_hold
        p_pre = p_grasp + np.array([0.0, 0.0, 0.08])
        self.ik["right"].set_posture(L.RIGHT_PREGRASP_ARM)
        self.target["right_hand"] = np.tile(_hand_vec(L.OPEN_POSTURE), (self.N, 1))
        self.log("reach above the object")
        yield from self._wait(0.3)
        yield from self._move("right", p_pre, R, 0.8)
        self.log("descend")
        touched = yield from self._move("right", p_grasp, R, 1.6, guard=lambda: self.state["right"]["force"].max() >
                                        3 * L.PAD_TOUCH_FORCE)  # fmt: skip
        if touched:
            self.log("a pad touched the object while descending: grasp from here")
        self.log("close the fingers until each pad touches")
        closer = GuardedClose(self.N, _hand_vec(L.OPEN_POSTURE), _hand_vec(L.GRASP_POSTURE["cube"]),
                              self.steps(1.5), L.PAD_TOUCH_FORCE, 0.0, fingers=(0, 1, 2, 3))  # fmt: skip
        for _ in range(self.steps(2.0)):
            self.target["right_hand"] = closer.step(self.state["right"]["force"])
            yield
            if closer.done.all():
                break
        touched_fingers = closer.stopped.copy()
        self._set_grip(closer.q())
        self.grip_extra[:] = np.where(touched_fingers, L.SQUEEZE, 0.0)
        self._apply_grip()
        yield from self._wait(0.4)
        if not self._held().any():
            self.log("nothing between the fingers: pick-up failed")
            return False
        self.mapping = True  # the holding pads already tell where the object is
        self.log("lift")
        yield from self._move("right", p_grasp + np.array([0.0, 0.0, 0.10]), R, 1.2)
        if not self._held().any():
            self.log("the object slipped out while lifting: pick-up failed")
            return False
        return True

    def _pick_up_policy(self):
        """The trained pick-up policy (``OpenarmHandTasks-TactileGrasp-Teacher``) until it holds the object near
        the presentation point; then the scripted hold takes over with the policy's last grip."""
        self.phase = "pick-up (policy)"
        self.log("pick-up by the trained policy")
        near_steps = 0
        for _ in range(self.steps(10.0)):
            self.target["right_arm"] = ("policy",)
            yield
            st = self.state["right"]
            grasp = np.stack([st["mount_p"][e] + st["mount_R"][e] @ self.c_hold for e in range(self.N)])
            near = np.linalg.norm(grasp - np.asarray(L.PRESENT_POS), axis=1) < 0.05
            near_steps = near_steps + 1 if (near & self._held()).all() else 0
            if near_steps >= self.steps(0.5):
                break
        if not self._held().any():
            self.log("the policy did not pick the object up")
            return False
        q_hand = self._hand_now("right")
        last = self.last_policy_action[:, 7:].cpu().numpy()
        self._set_grip(q_hand + self.hand_scale * last)
        self._hold_pose("right")
        self.mapping = True
        yield from self._wait(0.3)
        return True

    def _settle(self):
        """Hold still until the holding wrist's IMU is still; weigh the object; new reference for slip; register."""
        self.phase = self.phase.split(":")[0] + ": settle"
        self._hold_pose("right")
        for _ in range(self.steps(1.5)):
            yield
            if all(m.still for m in self.imu["right"]):
                break
        st, left = self.state["right"], self.state["left"]
        for e in range(self.N):
            if self.slip_pending[e]:
                self._register_pending(e)
            self.slip_reference[e] = {"contact": st["contact"][e].copy(), "cop": self.cop_smooth[e].copy()}
            mon = self.imu["right"][e]
            if mon.still and not left["contact"][e].any():
                up_w = st["imu_R"][e] @ mon.up
                force = st["total"][e][st["contact"][e]].sum(axis=0)
                mass = max(-(force @ up_w), 0.0) / GRAVITY
                self.mass_estimates[e].append(mass)
                tilt = math.degrees(math.acos(float(np.clip(up_w[2], -1.0, 1.0))))
                if e == 0:
                    self.log(f"still: weight on the fingertips {mass * 1000:.0f} g (median"
                             f" {np.median(self.mass_estimates[e]) * 1000:.0f} g); IMU 'up' vs. kinematics"
                             f" {tilt:.1f} deg")  # fmt: skip

    def _feel(self, name: str, u: np.ndarray, roll_deg: float, first: bool):
        """The left hand feels the held object from direction ``u``: around to a standoff, approach until a pad
        touches (or the grasp centre reaches the object), close all five fingers until each pad touches, release,
        back off."""
        self.phase = self.phase.split(":")[0] + f": feel from {name}"
        u = u / np.linalg.norm(u)
        R_l = L.feel_rotation(u, roll_deg, "cube")
        centre = np.stack([self.object_center_w(e) for e in range(self.N)])
        far = centre - 1.3 * L.FEEL_STANDOFF * u - R_l @ self.c_feel
        stand = centre - L.FEEL_STANDOFF * u - R_l @ self.c_feel
        touch = centre - R_l @ self.c_feel
        open_q = _hand_vec(L.FEEL_OPEN_POSTURE)
        self.target["left_hand"] = np.tile(open_q, (self.N, 1))
        self.ik["left"].set_posture(L.LEFT_HOME_ARM)
        if not first:  # go round: out, over, in
            p, R = self._pose_now("left")
            out = centre + 1.3 * (p + np.einsum("eij,j->ei", R, self.c_feel) - centre)
            yield from self._move("left", out - np.einsum("eij,j->ei", R, self.c_feel), R, 0.6)
        yield from self._move("left", far, R_l, 1.2)
        yield from self._move("left", stand, R_l, 0.6)
        hit = yield from self._move("left", touch, R_l, 1.8,
                                    guard=lambda: (self.state["left"]["force"] > L.PAD_TOUCH_FORCE).any())  # fmt: skip
        closer = GuardedClose(self.N, open_q, _hand_vec(L.FEEL_CLOSED_POSTURE), self.steps(1.2), L.PAD_TOUCH_FORCE,
                              0.03, fingers=(0, 1, 2, 3, 4))  # fmt: skip
        for _ in range(self.steps(1.8)):
            self.target["left_hand"] = closer.step(self.state["left"]["force"])
            yield
            if closer.done.all():
                break
        n_touch = int(closer.stopped[0].sum())
        self.log(f"felt from {name}: {n_touch} of 5 fingertips touched" + (" (stopped on first touch)" if hit else ""))
        yield from self._wait(0.3)
        n = self.steps(0.5)
        q_closed = closer.q()
        for i in range(1, n + 1):
            self.target["left_hand"] = q_closed + _ease(i / n) * (open_q[None] - q_closed)
            yield
        yield from self._move("left", stand, R_l, 0.8)
        for e in range(self.N):
            if self.slip_pending[e]:
                self._register_pending(e)

    # ------------------------------------------------------------------------------------------------------------
    # live view and results
    # ------------------------------------------------------------------------------------------------------------

    def _object(self, e: int):
        objs = [o for o in self.maps[e].objects if o.num_contacts]
        return max(objs, key=lambda o: o.num_contacts) if objs else None

    def _show(self) -> None:
        if self.state is None:
            return
        view = self.view
        view.set_time(self.t)
        for side in SIDES:
            st = self.state[side]
            for f in range(5):
                view.scalar(f"fingertip_force/{side}/{PAD_NAMES[f]}", float(st["force"][0, f]))
            view.scalar(f"imu/{side}/acc", float(np.linalg.norm(st["acc"][0])))
            view.scalar(f"imu/{side}/gyro", float(np.linalg.norm(st["gyro"][0])))
        obj = self._object(0)
        if obj is None:
            return
        view.contacts(obj.points_env(), np.asarray(obj.sensors))
        mon = self.imu["right"][0]
        up_o = self.dir_to_obj(0, self.state["right"]["imu_R"][0] @ mon.up)
        view.arrow("up_from_imu", np.zeros(3), 0.06 * up_o)
        changed = obj.version != self._fit_version[0] or obj.dirty
        if changed and self.t - self._last_fit >= self.refit_period:
            self._last_fit = self.t
            obj.fit()
            self._fit_version[0] = obj.version
            verts, faces, std = obj.mesh()
            view.surface(verts, faces, std)
            self._surface_obj = (verts, std)
            sh = obj.shape
            if sh is not None:
                mass = np.median(self.mass_estimates[0]) * 1000 if self.mass_estimates[0] else float("nan")
                text = (f"{sh.describe()}\n{obj.num_contacts} contacts, rms {sh.rms * 1000:.1f} mm, "
                        f"weight on the fingertips {mass:.0f} g\nphase: {self.phase}")  # fmt: skip
                view.shape(sh.kind, sh.center, sh.size, sh.axes, sh.radius, text)
        if self.markers is not None:
            P = obj.points_env()
            hands = (np.asarray(obj.sensors) >= 5).astype(int)
            verts, std = self._surface_obj
            self.markers.draw(0, self.obj_to_world(0, P) if len(P) else P, hands,
                              self.obj_to_world(0, verts) if len(verts) else verts, std)  # fmt: skip

    def ground_truth(self, e: int) -> dict | None:
        """The true object in the object frame (evaluation only)."""
        if self._true_hand_pose[e] is None:
            return None
        c_h, R_h = self._true_hand_pose[e]
        c = self.A_R[e] @ c_h + self.A_t[e]
        R = self.A_R[e] @ R_h
        if self.kind == "ball":
            return {"name": "ball", "kind": "sphere", "center": c.tolist(), "radius": L.BALL_RADIUS}
        return {"name": "cube", "kind": "box", "center": c.tolist(), "size": [L.CUBE_SIZE] * 3,
                "quat": _quat_xyzw(R).tolist()}  # fmt: skip

    def finish(self, out_dir: str) -> list[dict]:
        """Save every environment's model (with its evaluation against the true object) and the event log."""
        os.makedirs(out_dir, exist_ok=True)
        reports = []
        for e in range(self.N):
            d = os.path.join(out_dir, f"env{e}")
            if self.slip_pending[e]:
                self._register_pending(e)
            gt = self.ground_truth(e)
            masses = self.mass_estimates[e]
            extra = {
                "frame": "object frame = holding (right) hand mount, origin at the grasp centre",
                "object": self.kind,
                "true_mass_kg": L.OBJECT_MASS.get(self.kind),
                "estimated_mass_kg": float(np.median(masses)) if masses else None,
                "pickup": "in hand at start" if self.start_in_hand else self.pickup,
                "failed": self.failed,
                "sim_time_s": round(self.t, 2),
                "wall_time_s": round(time.time() - self.wall_start, 1),
                "imu_events": {s: len(self.imu[s][e].events) for s in SIDES},
                "frame_correction": {"R": self.A_R[e].tolist(), "t": self.A_t[e].tolist()},
            }
            report = self.maps[e].save(d, ground_truth=[gt] if gt else None, extra=extra)
            with open(os.path.join(d, "events.json"), "w") as f:
                json.dump([ev for ev in self.events if ev.get("env", e) == e], f, indent=1, default=float)
            reports.append(report)
            if self.verbose:
                for o in report["objects"]:
                    shape = o.get("shape", {})
                    ev = o.get("evaluation", {})
                    mass = extra["estimated_mass_kg"]
                    mass = float("nan") if mass is None else mass
                    print(f"[tactile-inhand] env {e}: {shape.get('label', '?')} from {o['num_contacts']} contacts;"
                          f" size error {ev.get('size_error_mm', float('nan')):.1f} mm, surface"
                          f" {ev.get('surface_accuracy_mm', float('nan')):.1f} mm, touched"
                          f" {100 * ev.get('touched_fraction', 0):.0f} %; mass {mass:.3f} kg"
                          f" (true {extra['true_mass_kg']})")  # fmt: skip
        self.view.close()
        return reports


def quat_xyzw_to_matrix_batch(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from quaternions (..., 4) in (x, y, z, w)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)  # fmt: skip
