# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tactile mapping: the OpenArm with the Wuji hands feels a cube and a ball with its fingertips only.

The scene is the sorting scene (robot on its stand at the Seattle lab table) without the forceps and the container.
A 5 cm cube lies in front of the right hand and a 6 cm ball in front of the left hand, each placed at random within
2 cm of its spot (the cube also turned at random) at every reset, so the robot cannot know exactly where they are.
Every finger link that senses touch has a contact sensor (see ``mdp/tactile.py``).

Each arm is driven by a fingertip IK action (target point and finger direction of its index fingertip, see
``mdp/fingertip_ik.py``); the hands hold a pointing posture (index finger straight, the others curled). The
exploration itself (where to touch next) and the map are not part of the environment: they run in
``scripts/tactile_explore.py`` on top of it, like a policy, using only the fingertip poses and the touch readings.

Two variants:

* ``TactileMappingEnvCfg``: the objects are held in place (kinematic), as if clamped: pure shape mapping.
* ``TactileMappingFreeEnvCfg``: the objects are free; a touch can push them, so the map also has to track where
  they are (tactile SLAM).

Physics: the robot's links have gravity off, as if the arm controller compensated gravity (real torque-controlled
arms do), so the fingertip IK has no gravity sag; everything else falls normally.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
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
from ...mdp.actions_cfg import FingertipIKActionCfg
from ...mdp.tactile import tactile_sensor_cfgs

##
# Robot: contact reporting on, gravity compensated, start pose with pointing hands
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
# Objects
##


def _object_rigid_props(fixed: bool, angular_damping: float) -> list:
    if fixed:
        return [sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]
    return [
        sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
        PhysxRigidBodyCfg(
            linear_damping=0.5,
            angular_damping=angular_damping,
            max_depenetration_velocity=1.0,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
        ),
    ]


def cube_cfg(fixed: bool) -> RigidObjectCfg:
    """The small cube; ``fixed`` makes it kinematic (held in place)."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(L.CUBE_SIZE, L.CUBE_SIZE, L.CUBE_SIZE),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.42, 0.12)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
            rigid_props=_object_rigid_props(fixed, angular_damping=0.5),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=L.CUBE_MASS),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(L.CUBE_REGION[0], L.CUBE_REGION[1], L.TABLE_TOP_Z + L.CUBE_SIZE / 2), rot=(0.0, 0.0, 0.0, 1.0)
        ),
    )


def ball_cfg(fixed: bool) -> RigidObjectCfg:
    """The ball; ``fixed`` makes it kinematic. A free ball gets angular damping, like rolling resistance."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=L.BALL_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.45, 0.85)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
            rigid_props=_object_rigid_props(fixed, angular_damping=5.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=L.BALL_MASS),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(L.BALL_REGION[0], L.BALL_REGION[1], L.TABLE_TOP_Z + L.BALL_RADIUS), rot=(0.0, 0.0, 0.0, 1.0)
        ),
    )


##
# Scene
##


@configclass
class TactileMappingSceneCfg(SortingSceneCfg):
    """The sorting scene; the environment config swaps the robot, removes the instruments, adds objects and sensors."""


##
# MDP
##


@configclass
class ActionsCfg:
    """Index fingertip targets for both arms (6 each), pointing-hand joint offsets for both hands (20 each).

    An all-zero action holds both fingertips where they are and keeps the pointing hands.
    """

    right_arm = FingertipIKActionCfg(
        asset_name="robot",
        joint_names=["openarm_right_joint[1-7]"],
        body_name=L.FINGERTIP_BODY["right"],
        tcp_offset=L.TCP_OFFSET,
        finger_axis=L.FINGER_AXIS,
    )
    left_arm = FingertipIKActionCfg(
        asset_name="robot",
        joint_names=["openarm_left_joint[1-7]"],
        body_name=L.FINGERTIP_BODY["left"],
        tcp_offset=L.TCP_OFFSET,
        finger_axis=L.FINGER_AXIS,
    )
    right_hand = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["r_.*"], scale=1.0, use_default_offset=True
    )
    left_hand = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["l_.*"], scale=1.0, use_default_offset=True)


@configclass
class ObservationsCfg:
    """Touch and proprioception only (no object poses)."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        fingertip_forces = ObsTerm(func=mdp.fingertip_forces)
        fingertip_contacts = ObsTerm(func=mdp.fingertip_contacts_b)
        index_fingertips = ObsTerm(func=mdp.index_fingertips_b)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Robot back to its start pose; the objects at random spots in their regions."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )
    reset_objects = EventTerm(func=mdp.reset_objects, mode="reset")


@configclass
class RewardsCfg:
    """Placeholder: the skill is scripted (``scripts/tactile_explore.py``), not learned."""

    alive = RewTerm(func=mdp.is_alive, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Environments
##


@configclass
class TactileMappingEnvCfg(ManagerBasedRLEnvCfg):
    """Feel a cube (right hand) and a ball (left hand) that are held in place."""

    sim: SimulationCfg = SimulationCfg()
    scene: TactileMappingSceneCfg = TactileMappingSceneCfg(num_envs=1, env_spacing=3.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    objects_fixed: bool = True
    """Whether the objects are held in place (read by the exploration script: no object tracking needed)."""

    def __post_init__(self) -> None:
        """Scene contents, simulation timing, physics and the viewer."""
        self.scene.robot = ROBOT_CFG
        self.scene.artery_forceps = None
        self.scene.sterilizing_container = None
        self.scene.cube = cube_cfg(fixed=self.objects_fixed)
        self.scene.ball = ball_cfg(fixed=self.objects_fixed)
        for name, sensor_cfg in tactile_sensor_cfgs().items():
            setattr(self.scene, name, sensor_cfg)
        # timing of Wuji's Isaac Lab hand config (wuji-isaaclab): physics dt 0.01 s, decimation 2 -> 50 Hz control
        self.sim.dt = 0.01
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 1800.0  # one exploration fits easily; the script stops when the map is done
        # one GPU partition: Isaac Lab known issue for more than 32 envs with an articulation of over 64 links
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.01, gpu_max_num_partitions=1)
        # viewer: in front of the table looking back at both hands, the objects and the maps floating above them
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.25, 0.0, 0.75), lookat=(0.42, 0.0, 0.10))


@configclass
class TactileMappingFreeEnvCfg(TactileMappingEnvCfg):
    """The same with free objects: touches can push them (tactile SLAM: map and object poses together)."""

    objects_fixed: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.reset_objects.params = {"drop_height": 0.001, "write_velocity": True}
        self.terminations.object_off_table = DoneTerm(func=mdp.object_off_table)
