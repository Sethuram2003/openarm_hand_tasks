# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sorting task: the scene.

The OpenArm with the Wuji hands stands on a stand at the long side of the Seattle lab table, with the artery forceps
in front of its right hand and the open sterilizing container on its left. Only the scene is set up so far: the
action, observation, event, reward and termination terms below are placeholders made of Isaac Lab's own MDP terms,
so the environment runs and the robot holds its start pose. The task terms come next.

Layout (metres, one environment; x points away from the robot towards the table, z up):
  * table top at z = 0 and floor at z = -1.05, as in Isaac Lab's lift scenes (GroundPlane at -1.05).
  * Seattle lab table: its collision box is 0.91 x 1.28 m with the top at z = -0.003. It is turned 180 deg about z so
    the 1.28 m side faces the robot and the thin part of its visual mesh that stands 0.7 m past one end of the table
    is behind the robot. At (0.565, 0.156) its near edge is at x = 0.11 (1.5 cm in front of the torso, whose front
    is at x = 0.095) and the top spans y = -0.64 .. 0.64.
  * robot origin (bottom of the torso column) at z = -0.33: shoulders 0.37 m above the table top, and in the start
    pose the elbows, forearms and hands 0.15 m above it.
  * stand under the robot: the torso footprint (0.25 x 0.19 m), from the floor to 2 mm below the robot.
  * forceps lying flat at (0.42, -0.10), rings towards the robot; open container at (0.42, 0.40).
"""

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from openarm_hand_tasks.assets import TABLE_INSTANCEABLE_USD
from openarm_hand_tasks.assets.data.Artery_forceps import ARTERY_FORCEPS_CFG
from openarm_hand_tasks.assets.data.Openarm_hand import OPENARM_HAND_CFG
from openarm_hand_tasks.assets.data.Sterilizing_container import STERILIZING_CONTAINER_CFG

from ... import mdp

##
# Layout
##

FLOOR_Z = -1.05
TABLE_POS = (0.565, 0.156, 0.0)
TABLE_ROT = (0.0, 0.0, 1.0, 0.0)  # (x, y, z, w): 180 deg about z
ROBOT_BASE_Z = -0.33
STAND_HEIGHT = (ROBOT_BASE_Z - 0.002) - FLOOR_Z  # 0.718 m
STAND_SIZE = (0.25, 0.19, STAND_HEIGHT)
STAND_POS = (-0.03, 0.0, FLOOR_Z + STAND_HEIGHT / 2)
FORCEPS_POS = (0.42, -0.10, 0.003)  # 3 mm above the table's collision top; it settles on the table
FORCEPS_ROT = (0.0, 0.0, 1.0, 0.0)  # (x, y, z, w): 180 deg about z, rings towards the robot
CONTAINER_POS = (0.42, 0.40, 0.0)  # 5 cm clear of the left forearm and hand in the start pose


##
# Scene
##


@configclass
class SortingSceneCfg(InteractiveSceneCfg):
    """Robot on its stand at the table; artery forceps and sterilizing container on the table."""

    robot: ArticulationCfg = OPENARM_HAND_CFG.replace(
        init_state=OPENARM_HAND_CFG.init_state.replace(pos=(0.0, 0.0, ROBOT_BASE_Z))
    )

    robot_stand = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RobotStand",
        init_state=AssetBaseCfg.InitialStateCfg(pos=STAND_POS),
        spawn=sim_utils.CuboidCfg(
            size=STAND_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.22)),
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_POS, rot=TABLE_ROT),
        spawn=sim_utils.UsdFileCfg(usd_path=str(TABLE_INSTANCEABLE_USD)),
    )

    artery_forceps: ArticulationCfg = ARTERY_FORCEPS_CFG.replace(
        init_state=ARTERY_FORCEPS_CFG.init_state.replace(pos=FORCEPS_POS, rot=FORCEPS_ROT)
    )

    sterilizing_container = STERILIZING_CONTAINER_CFG.replace(
        init_state=AssetBaseCfg.InitialStateCfg(pos=CONTAINER_POS)
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, FLOOR_Z)),
        spawn=sim_utils.GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# MDP placeholders: Isaac Lab's own terms, only so the environment runs; replaced when the task is written
##


@configclass
class ActionsCfg:
    """Joint-position targets around the start pose: an all-zero action holds it."""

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
    """Robot joint state."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observation terms."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset everything to the start state."""

    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class RewardsCfg:
    """Placeholder reward."""

    alive = RewTerm(func=mdp.is_alive, weight=1.0)


@configclass
class TerminationsCfg:
    """Timeout only."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Environment
##


@configclass
class SortingEnvCfg(ManagerBasedRLEnvCfg):
    """OpenArm + Wuji hands at the table with the artery forceps and the sterilizing container."""

    sim: SimulationCfg = SimulationCfg()
    scene: SortingSceneCfg = SortingSceneCfg(num_envs=1, env_spacing=3.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Set simulation timing, physics and the viewer."""
        # timing of Wuji's Isaac Lab hand config (wuji-isaaclab): physics dt 0.01 s, decimation 2 -> 50 Hz control
        self.sim.dt = 0.01
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        # PhysX. One GPU partition: Isaac Lab known issue for more than 32 envs with an articulation of over 64 links
        self.sim.physics = PhysxCfg(gpu_max_num_partitions=1)
        # viewer: front right of the table, looking at the robot's work area
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, -1.3, 0.9), lookat=(0.35, 0.0, 0.05))
