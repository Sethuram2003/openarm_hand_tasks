# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""OpenArm bimanual with two Wuji Hand 2.2 glove hands: one fixed-base articulation (123 bodies, 54 joints).

Asset: assets/data/robot/openarm_w_hand/openarm_hand.usda, the robot-only file made from the saved Isaac Sim
stage World1.usd (same folder); its parts load from ./SubUSDs.

Where every value comes from (nothing tuned here):
  * arm, openarm_{left,right}_joint1-7: isaaclab_assets.robots.openarm.OPENARM_BI_CFG (Isaac Lab 3.0.0):
    spawn rigid/articulation properties, effort and velocity limits, stiffness 80, damping 4.
  * hands, r_* / l_* (20 joints each): wuji-technology/wuji-isaaclab, hand2_constants.HAND2_DRIVE:
    per-joint stiffness, damping, effort limit and armature, velocity limit 100 rad/s, no friction.
    Wuji publishes these for the right hand; the left hand uses the same value for the same joint.
  * start pose: forearms level and pointing forward (joint4 = 90 deg), palms turned to face each other
    (joint5 = -/+1.5 rad, just inside the +/-90 deg limit), thumbs up, all finger joints 0 (open hands).
    From the asset's joint frames: the hand mounts sit 0.27 m in front of the robot origin, 0.48 m above it
    and 0.31 m apart.
"""

import math

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from openarm_hand_tasks.assets import OPENARM_HAND_USD

ARM_JOINTS = ["openarm_left_joint[1-7]", "openarm_right_joint[1-7]"]

# Wuji Hand 2, wuji-isaaclab hand2_constants.HAND2_DRIVE, keyed by the USD joint name without its r_/l_ prefix:
# (stiffness N·m/rad, damping N·m·s/rad, effort limit N·m, armature kg·m²)
WUJI_HAND2_DRIVE: dict[str, tuple[float, float, float, float]] = {
    "thumb_cmc_flex": (1.354985, 0.04769, 1.02, 0.0005),
    "thumb_cmc_abd": (2.198821, 0.062838, 0.83, 0.0005),
    "thumb_mcp": (0.886467, 0.027982, 0.35, 0.0002),
    "thumb_ip": (0.654026, 0.020457, 0.21, 0.0002),
    "index_finger_mcp_flex": (1.345207, 0.047402, 1.05, 0.0005),
    "index_finger_mcp_abd": (0.88946, 0.027239, 0.38, 0.0002),
    "index_finger_pip": (0.779361, 0.024489, 0.31, 0.0002),
    "index_finger_dip": (0.656424, 0.020508, 0.30, 0.0002),
    "middle_finger_mcp_flex": (1.299313, 0.045699, 1.06, 0.0005),
    "middle_finger_mcp_abd": (0.942641, 0.027846, 0.39, 0.0002),
    "middle_finger_pip": (0.73725, 0.023408, 0.32, 0.0002),
    "middle_finger_dip": (0.710314, 0.022366, 0.29, 0.0002),
    "ring_finger_mcp_flex": (1.276892, 0.046209, 1.02, 0.0005),
    "ring_finger_mcp_abd": (1.013334, 0.028704, 0.41, 0.0002),
    "ring_finger_pip": (0.859159, 0.027436, 0.28, 0.0002),
    "ring_finger_dip": (0.648064, 0.020448, 0.30, 0.0002),
    "pinky_mcp_flex": (1.102915, 0.043816, 0.87, 0.0005),
    "pinky_mcp_abd": (0.910201, 0.026593, 0.36, 0.0002),
    "pinky_pip": (0.861968, 0.027476, 0.28, 0.0002),
    "pinky_dip": (0.656704, 0.020611, 0.30, 0.0002),
}
WUJI_HAND2_VELOCITY_LIMIT = 100.0
"""rad/s. Wuji: "Not a hardware limit: it only has to stay above anything the fingers ever reach." """

HAND_JOINTS = [f"{side}_{name}" for side in ("r", "l") for name in WUJI_HAND2_DRIVE]


def _hand_field(index: int) -> dict[str, float]:
    """One column of WUJI_HAND2_DRIVE for both hands, keyed by full joint name."""
    return {f"{side}_{name}": values[index] for side in ("r", "l") for name, values in WUJI_HAND2_DRIVE.items()}


OPENARM_HAND_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(OPENARM_HAND_USD),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_(left|right)_joint[1-3]": 0.0,
            "openarm_(left|right)_joint4": math.pi / 2,
            "openarm_left_joint5": 1.5,
            "openarm_right_joint5": -1.5,
            "openarm_(left|right)_joint[6-7]": 0.0,
            "[lr]_.*": 0.0,
        },
    ),
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINTS,
            joint_velocity_limit={
                "openarm_(left|right)_joint[1-4]": 2.175,
                "openarm_(left|right)_joint[5-7]": 2.61,
            },
            joint_effort_limit={
                "openarm_(left|right)_joint[1-2]": 40.0,
                "openarm_(left|right)_joint[3-4]": 27.0,
                "openarm_(left|right)_joint[5-7]": 7.0,
            },
            stiffness=80.0,
            damping=4.0,
        ),
        "wuji_hands": ImplicitActuatorCfg(
            joint_names_expr=HAND_JOINTS,
            stiffness=_hand_field(0),
            damping=_hand_field(1),
            joint_effort_limit=_hand_field(2),
            armature=_hand_field(3),
            joint_velocity_limit=WUJI_HAND2_VELOCITY_LIMIT,
            friction=0.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""OpenArm bimanual + Wuji Hand 2.2 glove hands. The scene sets the root position."""
