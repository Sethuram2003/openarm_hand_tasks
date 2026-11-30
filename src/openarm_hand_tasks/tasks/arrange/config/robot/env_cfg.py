# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arrange task: the OpenArm with the Wuji hands puts four closed artery forceps into the sterilizing container.

The scene is the sorting scene (robot on its stand at the Seattle lab table) with the NVIDIA SimReady sterilizing
container (lid off, fixed) turned to face the robot in front of it, the single sorting forceps removed, and four
forceps that start outside the container: two on each side, at random spots and turns (see ``layout.py``).

The forceps are placed one after another: the right hand fills the right half of the container and the left hand the
left half, two slots each, far row first, the sides alternating. The policy always works on the current target; once
it lies in its slot and is let go, the next forceps becomes the target. A teacher policy is trained on the exact
simulator state with rewards shaped like Isaac Lab's lift task (see ``mdp/rewards.py``).

Normal human speed: the arm joints are limited to 1.0 rad/s (shoulder, elbow) and 1.5 rad/s (wrist), the finger
joints to 3.0 rad/s, hand speeds above 0.5 m/s are penalised, and the action-rate and joint-velocity penalties grow
during training, as in Isaac Lab's reach tasks.

The forceps are closed and locked (hinge held at +8 deg); opening them is a later skill.
"""

import math

from isaaclab_physx.physics import PhysxCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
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
from openarm_hand_tasks.assets.data.Openarm_hand import OPENARM_HAND_CFG
from openarm_hand_tasks.assets.data.Sterilizing_container import STERILIZING_CONTAINER_CFG
from openarm_hand_tasks.tasks.sorting.config.robot.env_cfg import ROBOT_BASE_Z, SortingSceneCfg

from ... import layout as L
from ... import mdp

##
# Robot: start pose above the container, joint speeds of a person
##

ROBOT_CFG = OPENARM_HAND_CFG.replace(
    init_state=OPENARM_HAND_CFG.init_state.replace(pos=(0.0, 0.0, ROBOT_BASE_Z), joint_pos=L.START_JOINT_POS),
    actuators={
        "openarm_arm": OPENARM_HAND_CFG.actuators["openarm_arm"].replace(
            joint_velocity_limit=L.HUMAN_ARM_JOINT_SPEED
        ),
        "wuji_hands": OPENARM_HAND_CFG.actuators["wuji_hands"].replace(
            joint_velocity_limit=L.HUMAN_FINGER_JOINT_SPEED
        ),
    },
)

##
# Container: the SimReady one, lid off and fixed, turned to face the robot
##

CONTAINER_CFG = STERILIZING_CONTAINER_CFG.replace(
    init_state=AssetBaseCfg.InitialStateCfg(pos=L.CONTAINER_POS, rot=L.CONTAINER_ROT)
)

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

_SPAWN_CENTRES = ((0.285, -0.31), (0.285, -0.415), (0.285, 0.31), (0.285, 0.415))
"""First spawn, rings towards the robot; the reset event lays the forceps out at random right after."""


def add_forceps(scene) -> None:
    """Add ``forceps_0 .. forceps_3`` to ``scene``."""
    for k, (cx, cy) in enumerate(_SPAWN_CENTRES):
        setattr(
            scene,
            f"forceps_{k}",
            FORCEPS_LOCKED_CFG.replace(
                prim_path=f"{{ENV_REGEX_NS}}/Forceps{k}",
                init_state=FORCEPS_LOCKED_CFG.init_state.replace(
                    pos=(cx + L.FORCEPS_CENTER_FROM_HINGE, cy, L.START_Z), rot=(0.0, 0.0, 1.0, 0.0)
                ),
            ),
        )


##
# Scene
##


@configclass
class ArrangeSceneCfg(SortingSceneCfg):
    """The sorting scene; the environment config moves the container, swaps the robot and adds the forceps."""


##
# MDP
##

IN_SLOT = {"xy_tolerance": 0.015, "yaw_tolerance": math.radians(10.0), "height_tolerance": 0.01, "max_speed": 0.05}
"""In its slot: centre within 1.5 cm, heading within 10 deg, on the basket floor, nearly still."""
PLACED = {**IN_SLOT, "release_distance": 0.03}
"""Placed: in its slot and no fingertip within 3 cm of its centre line."""


@configclass
class ActionsCfg:
    """Joint-position targets around the start pose for both arms and both hands (54)."""

    left_arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["openarm_left_joint.*"], scale=1.0, use_default_offset=True
    )
    right_arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["openarm_right_joint.*"], scale=1.0, use_default_offset=True
    )
    left_hand = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["l_.*"], scale=1.0, use_default_offset=True)
    right_hand = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["r_.*"], scale=1.0, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Privileged teacher observations (exact simulator state)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Robot state, target forceps, its slot, hands relative to it, the other forceps, last action."""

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
    """Reset the robot near its start pose, lay out the forceps, move on to the next forceps when one is placed."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    )
    reset_forceps = EventTerm(func=mdp.reset_arrangement, mode="reset")
    advance_target = EventTerm(func=mdp.advance_target, mode="interval", interval_range_s=(0.1, 0.1), params=PLACED)


@configclass
class RewardsCfg:
    """Lift-style shaping towards the slot (over the rim), placement bonus, penalties.

    The current target's terms pay at most 1 + 15 + 16 * 2 + 5 + 4 = 57 per step (reaching, lifting, slot tracking,
    fine, alignment). A placed forceps pays 60 per step, more than that, so putting a forceps down, letting go and
    starting on the next one never lowers the reward.
    """

    reaching = RewTerm(func=mdp.reach_target, weight=1.0, params={"std": 0.1})
    lifting = RewTerm(func=mdp.target_lifted, weight=15.0, params={"minimal_height": 0.04, "above_xy": 0.04})
    slot_tracking = RewTerm(
        func=mdp.slot_tracking,
        weight=16.0,
        params={"std": 0.3, "minimal_height": 0.04, "above_xy": 0.04, "clearance": 0.06},
    )
    slot_fine = RewTerm(func=mdp.slot_fine, weight=5.0, params={"std": 0.05, "above_xy": 0.04})
    alignment = RewTerm(func=mdp.slot_alignment, weight=4.0, params={"std": 0.3, "near_xy": 0.08})
    placed = RewTerm(func=mdp.placed_count, weight=60.0, params=IN_SLOT)
    others_displaced = RewTerm(func=mdp.others_displaced, weight=-10.0, params={"threshold": 0.02})
    hand_overspeed = RewTerm(func=mdp.hand_overspeed, weight=-2.0, params={"max_speed": L.HUMAN_HAND_SPEED})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class TerminationsCfg:
    """Episode time, a forceps not placed in time, or the current forceps fell off the table."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    target_timeout = DoneTerm(func=mdp.target_timeout, time_out=True, params={"seconds": 15.0})
    target_dropped = DoneTerm(
        func=mdp.target_dropped,
        params={"below_table": 0.05, "table_half_width": 0.62, "table_near_x": 0.10, "table_far_x": 1.0},
    )


@configclass
class CurriculumCfg:
    """Smoother and calmer motion as training goes on (as in Isaac Lab's reach tasks)."""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -0.005, "num_steps": 24000}
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 24000}
    )


##
# Environments
##


@configclass
class ArrangeTeacherEnvCfg(ManagerBasedRLEnvCfg):
    """Teacher: place the four forceps one after another into the container."""

    sim: SimulationCfg = SimulationCfg()
    scene: ArrangeSceneCfg = ArrangeSceneCfg(num_envs=512, env_spacing=3.0)  # SDF contacts: see the collision stack
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        """Scene contents, simulation timing, physics and the viewer."""
        self.scene.robot = ROBOT_CFG
        self.scene.sterilizing_container = CONTAINER_CFG
        self.scene.artery_forceps = None  # the sorting scene's single forceps
        add_forceps(self.scene)
        # timing of Wuji's Isaac Lab hand config (wuji-isaaclab): physics dt 0.01 s, decimation 2 -> 50 Hz control
        self.sim.dt = 0.01
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 60.0  # four forceps, at most 15 s each
        # PhysX, as Isaac Lab's lift task sets it for many contacting objects, plus one GPU partition
        # (Isaac Lab known issue for more than 32 envs with an articulation of over 64 links).
        # Collision stack: the SimReady forceps and container collide through SDF meshes (about 4000 triangles per
        # forceps half, 36000 in the basket). Lying on the table they need about 1.7 MB per environment, measured
        # (PhysX: "collisionStackSize buffer overflow ... Contacts have been dropped" at 1024 envs with the default
        # 64 MB). Isaac Lab's Factory task, also SDF, budgets 2 MB per environment (2**28 for 128); 2**31 gives the
        # default 512 environments 4 MB each, room for the hands and the placed forceps.
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_max_rigid_patch_count=4 * 5 * 2**15,
            gpu_found_lost_pairs_capacity=2**26,
            gpu_collision_stack_size=2**31,
            gpu_max_num_partitions=1,
        )
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, -1.3, 0.9), lookat=(0.3, 0.0, 0.05))


@configclass
class ArrangeTeacherEnvCfg_PLAY(ArrangeTeacherEnvCfg):
    """A few environments, for watching a checkpoint fill the container."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 4
