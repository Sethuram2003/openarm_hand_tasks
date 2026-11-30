# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fingertip IK action: place an index fingertip at a point, pointing in a direction (roll free).

Isaac Lab's differential IK action needs a full 6-DoF pose. For touching, only the fingertip position and the
direction the finger points matter; the roll of the hand about the finger does not. Forcing a roll makes many
useful approach directions unreachable for this arm (see ``layout.py``), so this term solves the 5-DoF task

    e = [ p_des - p ;  w (a x a_des) ]          J5 = [ Jv + Jw x r ;  w (I - a a^T) Jw ]
    dq = J5^T (J5 J5^T + l^2 I)^-1 e  +  (I - J5^+ J5) k (q_start - q)

every physics step, with ``p`` the probing point, ``a`` the finger direction, ``r`` the lever arm from the body
origin to the probing point, all in the robot base frame. The null-space term keeps the arm near its start pose,
which also resolves the hand's roll. The result is clipped per step and to the soft joint limits and sent as
joint position targets (as Isaac Lab's differential IK action does).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_inv, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import FingertipIKActionCfg


class FingertipIKAction(ActionTerm):
    """5-DoF fingertip IK for one arm (see module doc)."""

    cfg: FingertipIKActionCfg
    _asset: Articulation

    def __init__(self, cfg: FingertipIKActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)
        body_ids, body_names = self._asset.find_bodies(self.cfg.body_name)
        if len(body_ids) != 1:
            raise ValueError(f"Expected one body for '{self.cfg.body_name}', found {len(body_ids)}: {body_names}.")
        self._body_idx = body_ids[0]
        # same Jacobian indexing as isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction
        self._jacobi_body_idx = self._body_idx - 1 if self._asset.is_fixed_base else self._body_idx
        self._jacobi_joint_ids = [j + self._asset.num_base_dofs for j in self._joint_ids]
        n, dev = self.num_envs, self.device
        self._tcp_offset = torch.tensor(self.cfg.tcp_offset, dtype=torch.float32, device=dev).repeat(n, 1)
        axis = torch.tensor(self.cfg.finger_axis, dtype=torch.float32, device=dev)
        self._axis_local = (axis / axis.norm()).repeat(n, 1)
        self._raw_actions = torch.zeros(n, 6, device=dev)
        self._processed_actions = torch.zeros(n, 6, device=dev)
        self._target_pos = torch.zeros(n, 3, device=dev)
        self._target_axis = torch.zeros(n, 3, device=dev)
        self._holding = torch.zeros(n, dtype=torch.bool, device=dev)
        self._eye6 = torch.eye(6, device=dev).expand(n, 6, 6)
        self._eye3 = torch.eye(3, device=dev).expand(n, 3, 3)
        self._eyej = torch.eye(len(self._joint_ids), device=dev).expand(n, -1, -1)

    # -- properties -----------------------------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    # -- helpers --------------------------------------------------------------------------------------------

    def fingertip_pose_b(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Probing point (N, 3), finger direction (N, 3) and body-origin-to-probing-point lever (N, 3), base frame."""
        data = self._asset.data
        pos_b, quat_b = subtract_frame_transforms(
            data.root_pos_w.torch, data.root_quat_w.torch,
            data.body_pos_w.torch[:, self._body_idx], data.body_quat_w.torch[:, self._body_idx],
        )  # fmt: skip
        lever = quat_apply(quat_b, self._tcp_offset)
        return pos_b + lever, quat_apply(quat_b, self._axis_local), lever

    # -- operations -----------------------------------------------------------------------------------------

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        axis = actions[:, 3:6]
        norm = axis.norm(dim=-1, keepdim=True)
        valid = norm[:, 0] > 1e-3
        start_hold = ~valid & ~self._holding
        if start_hold.any():
            tcp, a, _ = self.fingertip_pose_b()
            self._target_pos[start_hold] = tcp[start_hold]
            self._target_axis[start_hold] = a[start_hold]
        self._holding[:] = ~valid  # in place: keep the buffer a normal (non-inference) tensor
        self._target_pos[valid] = actions[valid, :3]
        self._target_axis[valid] = (axis / norm.clamp_min(1e-9))[valid]
        self._processed_actions[:, :3] = self._target_pos
        self._processed_actions[:, 3:] = self._target_axis

    def apply_actions(self):
        cfg = self.cfg
        data = self._asset.data
        q = data.joint_pos.torch[:, self._joint_ids]
        jac = data.body_link_jacobian_w.torch[:, self._jacobi_body_idx]  # (N, 6, num_dofs)
        jac = jac[:, :, self._jacobi_joint_ids]  # (N, 6, J)
        rot_bw = matrix_from_quat(quat_inv(data.root_quat_w.torch))  # world -> base
        jv = torch.bmm(rot_bw, jac[:, :3])
        jw = torch.bmm(rot_bw, jac[:, 3:])
        tcp, a, lever = self.fingertip_pose_b()
        jv = jv + torch.linalg.cross(jw, lever[:, :, None].expand_as(jw), dim=1)  # velocity of the probing point
        proj = self._eye3 - a[:, :, None] * a[:, None, :]
        j5 = torch.cat([jv, cfg.axis_weight * torch.bmm(proj, jw)], dim=1)  # (N, 6, J)
        e_pos = self._target_pos - tcp
        e_norm = e_pos.norm(dim=-1, keepdim=True)
        e_pos = e_pos * torch.clamp(cfg.max_position_error / e_norm.clamp_min(1e-9), max=1.0)
        e = torch.cat([e_pos, cfg.axis_weight * torch.linalg.cross(a, self._target_axis, dim=-1)], dim=-1)
        jjt = torch.bmm(j5, j5.transpose(1, 2)) + (cfg.damping**2) * self._eye6
        pinv = torch.bmm(j5.transpose(1, 2), torch.linalg.inv(jjt))  # (N, J, 6)
        dq = torch.bmm(pinv, e[:, :, None])[:, :, 0]
        q_home = data.default_joint_pos.torch[:, self._joint_ids]
        null = self._eyej - torch.bmm(pinv, j5)
        dq = dq + torch.bmm(null, (cfg.posture_gain * (q_home - q))[:, :, None])[:, :, 0]
        scale = torch.clamp(cfg.max_joint_step / dq.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9), max=1.0)
        limits = data.soft_joint_pos_limits.torch[:, self._joint_ids]
        q_des = torch.clamp(q + dq * scale, limits[..., 0], limits[..., 1])
        self._asset.actuators.target_command.set_position_index(value=q_des, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._holding[env_ids] = False
