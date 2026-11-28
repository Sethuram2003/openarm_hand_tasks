# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arrange task: the OpenArm with the Wuji hands puts closed artery forceps into the six slots of a tray.

The scene is the sorting scene (robot on its stand at the Seattle lab table) without the container and the single
forceps, plus a flat tray of static boxes in front of the robot and several forceps (see ``layout.py``).

Teacher (``ArrangeTeacherEnvCfg``): reinforcement learning on the exact simulator state, one forceps at a time. Each
environment has four forceps: the target on a start spot beside the tray, its target slot on the same side (each hand
works its own side), and three others as clutter, either already arranged in other slots or lying on the other start
spots. Rewards follow Isaac Lab's lift task (reach, lift, coarse and fine goal tracking) with the slot as the goal, a
heading term near the slot, a bonus for every step the target lies in its slot let go, and a penalty for pushing
the others around. The episode does not end on success: the bonus keeps paying while the forceps stays placed.

Filling the tray (``ArrangeFillEnvCfg_PLAY``): six forceps on six start spots and an empty tray; the same policy runs
again and again, an interval event making the next forceps the target each time one is placed.

The forceps are closed and locked (hinge held at +8 deg); opening them is a later skill.
"""

import math

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from openarm_hand_tasks.assets.data.Artery_forceps import ARTERY_FORCEPS_CFG
from openarm_hand_tasks.tasks.sorting.config.robot.env_cfg import SortingSceneCfg

from ... import layout as L
from ... import mdp

##
# Tray: floor plate and four walls, static boxes
##

_TRAY_X, _TRAY_Y = L.TRAY_CENTER_XY
_INNER_X, _INNER_Y = L.TRAY_INNER
_WALL = L.TRAY_WALL_THICKNESS
_OUTER_X, _OUTER_Y = _INNER_X + 2 * _WALL, _INNER_Y + 2 * _WALL
_TRAY_MATERIAL = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.62, 0.65), metallic=0.8, roughness=0.35)


def _tray_box(size: tuple[float, float, float], pos: tuple[float, float, float], name: str) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Tray{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size, collision_props=sim_utils.UsdPhysicsCollisionCfg(), visual_material=_TRAY_MATERIAL
        ),
    )


_WALL_Z = L.TABLE_TOP_Z + L.TRAY_WALL_HEIGHT / 2

##
# Forceps: closed and held closed (ratchet engaged)
##

FORCEPS_LOCKED_CFG = ARTERY_FORCEPS_CFG.replace(
    init_state=ARTERY_FORCEPS_CFG.init_state.replace(joint_pos={L.FORCEPS_HINGE: L.FORCEPS_CLOSED_ANGLE}),
    actuators={
        # a stiff hinge drive at the closed angle stands in for the engaged ratchet
        "hinge": ImplicitActuatorCfg(joint_names_expr=[L.FORCEPS_HINGE], stiffness=5.0, damping=0.05),
    },
)


def add_forceps(scene, spots: tuple[tuple[float, float, float, float], ...]) -> None:
    """Add ``forceps_0 .. forceps_{n-1}`` to ``scene``, first spawned on ``spots`` (the reset event places them)."""
    for k, (x, y, z, yaw) in enumerate(spots):
        setattr(
            scene,
            f"forceps_{k}",
            FORCEPS_LOCKED_CFG.replace(
                prim_path=f"{{ENV_REGEX_NS}}/Forceps{k}",
                init_state=FORCEPS_LOCKED_CFG.init_state.replace(
                    pos=(x, y, z + 0.002), rot=(0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
                ),
            ),
        )


##
# Scene
##


@configclass
class ArrangeSceneCfg(SortingSceneCfg):
    """The sorting scene with the tray; the forceps are added by the environment configs."""

    tray_floor = _tray_box(
        (_OUTER_X, _OUTER_Y, L.TRAY_FLOOR_THICKNESS),
        (_TRAY_X, _TRAY_Y, L.TABLE_TOP_Z + L.TRAY_FLOOR_THICKNESS / 2),
        "Floor",
    )
    tray_wall_near = _tray_box(
        (_WALL, _OUTER_Y, L.TRAY_WALL_HEIGHT), (_TRAY_X - (_INNER_X + _WALL) / 2, _TRAY_Y, _WALL_Z), "WallNear"
    )
    tray_wall_far = _tray_box(
        (_WALL, _OUTER_Y, L.TRAY_WALL_HEIGHT), (_TRAY_X + (_INNER_X + _WALL) / 2, _TRAY_Y, _WALL_Z), "WallFar"
    )
    tray_wall_right = _tray_box(
        (_INNER_X, _WALL, L.TRAY_WALL_HEIGHT), (_TRAY_X, _TRAY_Y - (_INNER_Y + _WALL) / 2, _WALL_Z), "WallRight"
    )
    tray_wall_left = _tray_box(
        (_INNER_X, _WALL, L.TRAY_WALL_HEIGHT), (_TRAY_X, _TRAY_Y + (_INNER_Y + _WALL) / 2, _WALL_Z), "WallLeft"
    )


##
# MDP
##

PLACED = {
    "xy_tolerance": 0.02,
    "yaw_tolerance": math.radians(15.0),
    "height_tolerance": 0.01,
    "max_speed": 0.05,
    "release_distance": 0.07,
}
"""In the slot: centre within 2 cm, heading within 15 deg, on the tray floor, nearly still, palms 7 cm away."""


@configclass
class ActionsCfg:
    """Joint-position targets around the start pose for both arms and both hands (54)."""

    left_arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["openarm_left_joint.*"], scale=0.5, use_default_offset=True
    )
    right_arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["openarm_right_joint.*"], scale=0.5, use_default_offset=True
    )
    left_hand = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["l_.*"], scale=0.5, use_default_offset=True)
    right_hand = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["r_.*"], scale=0.5, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Privileged teacher observations (exact simulator state)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Robot state, target forceps, target slot, hands relative to the target, nearby forceps, last action."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        target_pose = ObsTerm(func=mdp.target_pose)
        target_velocity = ObsTerm(func=mdp.target_velocity)
        slot_pose = ObsTerm(func=mdp.slot_pose)
        target_to_slot = ObsTerm(func=mdp.target_to_slot)
        palms = ObsTerm(func=mdp.palms)
        fingertips = ObsTerm(func=mdp.fingertips_to_target)
        neighbours = ObsTerm(func=mdp.neighbours_to_slot, params={"count": 3})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset the robot near its start pose and lay out the forceps."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    )
    reset_forceps = EventTerm(func=mdp.reset_arrangement, mode="reset", params={"spot_set": "train"})


@configclass
class RewardsCfg:
    """Lift-style shaping towards the slot, placement bonus, penalties."""

    reaching = RewTerm(func=mdp.reach_target, weight=1.0, params={"std": 0.1})
    lifting = RewTerm(func=mdp.target_lifted, weight=15.0, params={"minimal_height": 0.04})
    slot_tracking = RewTerm(
        func=mdp.slot_tracking, weight=16.0, params={"std": 0.3, "minimal_height": 0.04, "near_xy": 0.05}
    )
    slot_tracking_fine = RewTerm(
        func=mdp.slot_tracking, weight=5.0, params={"std": 0.05, "minimal_height": 0.04, "near_xy": 0.05}
    )
    alignment = RewTerm(func=mdp.slot_alignment, weight=4.0, params={"std": 0.3, "near_xy": 0.10})
    placed = RewTerm(func=mdp.placed_bonus, weight=20.0, params=PLACED)
    others_displaced = RewTerm(func=mdp.others_displaced, weight=-10.0, params={"threshold": 0.02})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class TerminationsCfg:
    """Timeout, or the target fell off the table."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    target_dropped = DoneTerm(
        func=mdp.target_dropped, params={"below_table": 0.05, "table_half_width": 0.62, "table_far_x": 1.0}
    )


##
# Environments
##


@configclass
class ArrangeTeacherEnvCfg(ManagerBasedRLEnvCfg):
    """Teacher: place one forceps (of four) into its slot."""

    sim: SimulationCfg = SimulationCfg()
    scene: ArrangeSceneCfg = ArrangeSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Scene contents, simulation timing, physics and the viewer."""
        # not part of this task
        self.scene.artery_forceps = None
        self.scene.sterilizing_container = None
        add_forceps(self.scene, L.TRAIN_SPOTS)
        # timing of Wuji's Isaac Lab hand config (wuji-isaaclab): physics dt 0.01 s, decimation 2 -> 50 Hz control
        self.sim.dt = 0.01
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 12.0
        # PhysX, as Isaac Lab's lift task sets it for many contacting objects, plus one GPU partition
        # (Isaac Lab known issue for more than 32 envs with an articulation of over 64 links)
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_max_rigid_patch_count=4 * 5 * 2**15,
            gpu_found_lost_pairs_capacity=2**26,
            gpu_max_num_partitions=1,
        )
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, -1.3, 0.9), lookat=(0.35, 0.0, 0.05))


@configclass
class ArrangeTeacherEnvCfg_PLAY(ArrangeTeacherEnvCfg):
    """Teacher with a few environments, for watching a checkpoint."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class ArrangeFillEnvCfg_PLAY(ArrangeTeacherEnvCfg):
    """Fill the whole tray: six forceps, empty tray, the next forceps becomes the target after each placement."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1
        add_forceps(self.scene, L.FILL_SPOTS)  # forceps_0 .. forceps_5, replacing the four of the teacher
        self.events.reset_forceps.params = {
            "spot_set": "fill",
            "clutter_in_slot_prob": 0.0,
            "spot_xy_jitter": 0.003,
            "spot_yaw_jitter": 0.03,
        }
        self.events.advance_target = EventTerm(
            func=mdp.advance_fill_target, mode="interval", interval_range_s=(0.2, 0.2), params=PLACED
        )
        self.rewards.others_displaced = None  # the placed forceps have moved from their start spots on purpose
        self.episode_length_s = 120.0
