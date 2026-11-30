# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""In-hand tactile tasks: pick up a small cube or ball with the right hand, hold it, turn it and feel it.

The scene is the sorting scene (robot on its stand at the Seattle lab table) without the forceps and the container,
plus one object: a 5 cm cube or a 6 cm ball. The Wuji Hand 2.2 sensors are simulated as on the real hand: a tactile
pad on each of the five fingertips (normal and shear force, where the contact is) and a 6-axis IMU in each wrist
(see ``mdp/sensors.py``).

* ``TactileGraspEnvCfg`` (``OpenarmHandTasks-TactileGrasp-Teacher``, RL): the right hand picks the object up from
  the table (a cube in half of the environments, a ball in the other half) and carries it to a commanded point in
  front of the robot. Teacher observations: the right arm and hand joints, the five fingertip pads, the wrist IMU and
  the exact object state (privileged). Rewards follow Isaac Lab's lift task, with the fingertip pads deciding what
  counts as a grasp (``mdp/rewards.py``).
* ``TactileInHandEnvCfg`` (``OpenarmHandTasks-TactileInHand-Cube-Robot``) and ``TactileInHandBallEnvCfg``
  (``-Ball-Robot``): the two-hand exploration that ``scripts/tactile_inhand_explore.py`` runs. The object starts in
  the right hand (or on the table, to be picked up first by the scripted grasp or by the trained policy). The right
  hand turns it with its wrist and the left hand closes its five fingertips around it again and again. All ten pads
  build the 3D model. The right hand's action terms and the policy observations are the same as in the pick-up
  task, so the trained policy runs here unchanged.

Physics: the robot's links have gravity off, as if the arm controller compensated gravity (real torque-controlled
arms do); the object falls normally. Timing of Wuji's Isaac Lab hand config: physics dt 0.01 s, decimation 2.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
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
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from openarm_hand_tasks.assets.data.Openarm_hand import OPENARM_HAND_CFG
from openarm_hand_tasks.tasks.sorting.config.robot.env_cfg import ROBOT_BASE_Z, SortingSceneCfg

from ... import layout as L
from ... import mdp
from ...mdp.sensors import imu_cfgs, pad_sensor_cfgs

##
# Robot: contact reporting on, gravity compensated, pick-up start pose
##

ROBOT_CFG = OPENARM_HAND_CFG.replace(
    spawn=OPENARM_HAND_CFG.spawn.replace(
        activate_contact_sensors=True,
        # "/.*": every rigid link below the robot prim (a bare fragment would only reach the robot prim itself)
        rigid_props={"/.*": [PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0)]},
    ),
    init_state=OPENARM_HAND_CFG.init_state.replace(pos=(0.0, 0.0, ROBOT_BASE_Z), joint_pos=L.START_JOINT_POS),
)

##
# Object
##

_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8)
_COLORS = {"cube": (0.85, 0.42, 0.12), "ball": (0.15, 0.45, 0.85)}


def _rigid_props() -> list:
    return [
        sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
        PhysxRigidBodyCfg(
            linear_damping=0.1,
            angular_damping=0.5,
            max_depenetration_velocity=1.0,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
        ),
    ]


def _object(spawn) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*L.OBJECT_TABLE_XY, L.TABLE_TOP_Z + L.BALL_RADIUS + 0.01), rot=(0.0, 0.0, 0.0, 1.0)
        ),
    )


def object_cfg(kind: str) -> RigidObjectCfg:
    """One exact shape (``"cube"`` or ``"ball"``)."""
    common = {
        "visual_material": sim_utils.PreviewSurfaceCfg(diffuse_color=_COLORS[kind]),
        "physics_material": _MATERIAL,
        "rigid_props": _rigid_props(),
        "collision_props": sim_utils.UsdPhysicsCollisionCfg(),
        "mass_props": sim_utils.MassCfg(mass=L.OBJECT_MASS[kind]),
    }
    if kind == "cube":
        return _object(sim_utils.CuboidCfg(size=(L.CUBE_SIZE,) * 3, **common))
    return _object(sim_utils.SphereCfg(radius=L.BALL_RADIUS, **common))


def mixed_object_cfg() -> RigidObjectCfg:
    """A cube in half of the environments and a ball in the other half (heterogeneous cloning, as Isaac Lab's lift
    task does it: mesh shapes with convex-hull colliders)."""

    def common(kind: str) -> dict:
        return {
            "visual_material": sim_utils.PreviewSurfaceCfg(diffuse_color=_COLORS[kind]),
            "physics_material": _MATERIAL,
            "rigid_props": _rigid_props(),
            "collision_props": [
                sim_utils.UsdPhysicsCollisionCfg(),
                sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
            ],
            "mass_props": sim_utils.MassCfg(mass=L.OBJECT_MASS[kind]),
        }

    return _object(
        sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.MeshCuboidCfg(size=(L.CUBE_SIZE,) * 3, **common("cube")),
                sim_utils.MeshSphereCfg(radius=L.BALL_RADIUS, **common("ball")),
            ],
            random_choice=False,
        )
    )


##
# Scene
##


@configclass
class TactileInHandSceneCfg(SortingSceneCfg):
    """The sorting scene; the environment configs swap the robot, remove the instruments, add the object and the
    hand sensors."""


##
# MDP
##

ARM_ACTION_SCALE = 0.05
"""rad per control step (50 Hz) of the arm joints for an action of 1."""
HAND_ACTION_SCALE = 0.1
"""rad per control step of the finger joints for an action of 1."""

RIGHT_JOINTS = SceneEntityCfg(
    "robot", joint_names=[*L.arm_joint_names("right"), *L.hand_joint_names("right")], preserve_order=True
)
"""The joints the pick-up policy controls and observes."""


@configclass
class GraspActionsCfg:
    """Relative joint-position targets of the right arm (7) and the right hand (20). The left arm and hand hold the
    targets of the reset. An all-zero action holds the right arm and hand where they are."""

    right_arm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot", joint_names=L.arm_joint_names("right"), scale=ARM_ACTION_SCALE, preserve_order=True
    )
    right_hand = mdp.RelativeJointPositionActionCfg(
        asset_name="robot", joint_names=L.hand_joint_names("right"), scale=HAND_ACTION_SCALE, preserve_order=True
    )


@configclass
class InHandActionsCfg(GraspActionsCfg):
    """The pick-up actions, plus joint-position targets of the left arm (7) and hand (20) relative to the start pose
    (an all-zero action holds it). Joint vectors are in layout order (``layout.arm_joint_names`` and
    ``layout.hand_joint_names``)."""

    left_arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=L.arm_joint_names("left"),
        scale=1.0,
        use_default_offset=True,
        preserve_order=True,
    )
    left_hand = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=L.hand_joint_names("left"),
        scale=1.0,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class CommandsCfg:
    """Where to carry the object (robot base frame); resampled once per episode."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="r_mount",
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=L.CARRY_GOAL_RANGE[0],
            pos_y=L.CARRY_GOAL_RANGE[1],
            pos_z=(L.CARRY_GOAL_RANGE[2][0] - ROBOT_BASE_Z, L.CARRY_GOAL_RANGE[2][1] - ROBOT_BASE_Z),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class PickupPolicyObsCfg(ObsGroup):
    """Teacher observations of the pick-up policy (127 values): right arm and hand joints (27 + 27), the five
    fingertip pads (forces 15, contacts 5), the wrist IMU (6), the exact object pose and velocity (7 + 3), the
    grasp point to the object (3), the goal (7) and the last action (27)."""

    joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": RIGHT_JOINTS})
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": RIGHT_JOINTS})
    pad_forces = ObsTerm(func=mdp.pad_forces_hand, params={"side": "right"})
    pad_contacts = ObsTerm(func=mdp.pad_contacts, params={"side": "right"})
    wrist_imu = ObsTerm(func=mdp.wrist_imu, params={"side": "right"}, clip=(-20.0, 20.0))
    object_pose = ObsTerm(func=mdp.object_pose_b)
    object_lin_vel = ObsTerm(func=mdp.object_lin_vel_b, clip=(-5.0, 5.0))
    grasp_to_object = ObsTerm(func=mdp.grasp_point_to_object_b)
    goal = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
    actions = ObsTerm(func=mdp.policy_last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PickupPolicyObsCfg = PickupPolicyObsCfg()


@configclass
class GraspEventCfg:
    """Object friction and mass randomised once; at every reset the start pose (with joint noise) and the object at
    a random spot and turn in front of the right hand."""

    object_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.7, 1.2),
            "dynamic_friction_range": (0.6, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("object"), "mass_distribution_params": (0.6, 1.5), "operation": "scale"},
    )
    reset = EventTerm(func=mdp.reset_robot_and_object, mode="reset", params={"joint_noise": 0.05})


@configclass
class GraspRewardsCfg:
    """Isaac Lab's lift recipe (reach 1, lift 15, goal coarse 16 and fine 5, growing smoothness penalties) with the
    lift and the carry paid only while the thumb pad and a finger pad press on the object, plus a little for pad
    contact."""

    reaching = RewTerm(func=mdp.reach_grasp_point, weight=1.0, params={"std": 0.1})
    pad_contact = RewTerm(func=mdp.pad_contact_fraction, weight=0.5)
    grasping = RewTerm(func=mdp.thumb_and_finger_contact, weight=1.0)
    lifting = RewTerm(func=mdp.object_lifted_in_grasp, weight=15.0, params={"minimal_height": 0.04})
    goal_tracking = RewTerm(
        func=mdp.object_goal_tracking,
        weight=16.0,
        params={"std": 0.3, "minimal_height": 0.04, "command_name": "object_pose"},
    )
    goal_tracking_fine = RewTerm(
        func=mdp.object_goal_tracking,
        weight=5.0,
        params={"std": 0.05, "minimal_height": 0.04, "command_name": "object_pose"},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": RIGHT_JOINTS})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropped = DoneTerm(func=mdp.object_dropped)


@configclass
class CurriculumCfg:
    """Smoother and calmer motion as training goes on (as in Isaac Lab's lift and reach tasks)."""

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
class TactileGraspEnvCfg(ManagerBasedRLEnvCfg):
    """Teacher: pick the cube or the ball up with the right hand and carry it to the commanded point."""

    sim: SimulationCfg = SimulationCfg()
    scene: TactileInHandSceneCfg = TactileInHandSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: GraspActionsCfg = GraspActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: GraspEventCfg = GraspEventCfg()
    rewards: GraspRewardsCfg = GraspRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    object_kind: str = "mixed"
    """"cube", "ball" or "mixed" (half of the environments each)."""
    start_in_hand: bool = False
    """Start with the object held in the right hand at the presentation pose instead of on the table."""
    sensor_sides: tuple = ("right",)
    """Hands with simulated fingertip pads and wrist IMU."""
    contact_points: bool = False
    """Also report where on each pad the contact is (the tactile skill needs it, the policy does not)."""

    def __post_init__(self) -> None:
        """Scene contents, simulation timing, physics and the viewer."""
        self.scene.robot = ROBOT_CFG
        self.scene.artery_forceps = None
        self.scene.sterilizing_container = None
        self.scene.object = mixed_object_cfg() if self.object_kind == "mixed" else object_cfg(self.object_kind)
        sensors = {**pad_sensor_cfgs(self.sensor_sides, self.contact_points), **imu_cfgs(self.sensor_sides)}
        for name, sensor_cfg in sensors.items():
            setattr(self.scene, name, sensor_cfg)
        # timing of Wuji's Isaac Lab hand config (wuji-isaaclab): physics dt 0.01 s, decimation 2 -> 50 Hz control
        self.sim.dt = 0.01
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 8.0
        # PhysX as Isaac Lab's lift task sets it, plus one GPU partition (Isaac Lab known issue for more than 32 envs
        # with an articulation of over 64 links)
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_max_rigid_patch_count=4 * 5 * 2**15,
            gpu_found_lost_pairs_capacity=2**23,
            gpu_max_num_partitions=1,
        )
        # viewer: front right of the table, looking at the right hand and the object
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.15, -0.75, 0.60), lookat=(0.42, -0.12, 0.10))


@configclass
class TactileGraspEnvCfg_PLAY(TactileGraspEnvCfg):
    """A few environments, for watching a checkpoint pick the objects up."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 4
        self.events.reset.params = {"joint_noise": 0.0}


@configclass
class InHandEventCfg:
    """At every reset: the object in the right hand at the presentation pose (or on the table), no noise."""

    reset = EventTerm(func=mdp.reset_robot_and_object, mode="reset")


@configclass
class TactileInHandEnvCfg(TactileGraspEnvCfg):
    """Two-hand tactile exploration of the cube: held and turned by the right hand, felt by the left hand."""

    scene: TactileInHandSceneCfg = TactileInHandSceneCfg(num_envs=1, env_spacing=3.0)
    actions: InHandActionsCfg = InHandActionsCfg()
    events: InHandEventCfg = InHandEventCfg()

    object_kind: str = "cube"
    start_in_hand: bool = True
    sensor_sides: tuple = ("right", "left")
    contact_points: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 1800.0  # the exploration script stops when the model is done
        self.curriculum = None
        # carry the object to the presentation point (what the pick-up policy is asked for, too)
        x, y, z = L.PRESENT_POS_BASE
        ranges = self.commands.object_pose.ranges
        ranges.pos_x, ranges.pos_y, ranges.pos_z = (x, x), (y, y), (z, z)
        self.commands.object_pose.resampling_time_range = (1.0e6, 1.0e6)
        # viewer: in front of the robot, looking at both hands and the held object
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.05, 0.25, 0.55), lookat=(0.40, -0.05, 0.18))


@configclass
class TactileInHandBallEnvCfg(TactileInHandEnvCfg):
    """The same with the ball."""

    object_kind: str = "ball"
