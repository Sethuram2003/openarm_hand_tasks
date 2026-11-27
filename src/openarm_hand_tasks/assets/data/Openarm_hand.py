# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""SO-ARM101 robot configuration: the OFFICIAL Isaac Lab asset, set up as NVIDIA's SO-101 tutorial does.

Source of every setting (nothing here is invented):
  * asset: isaaclab_assets.robots.so101.SO101_CFG (Isaac Lab 3.0.0), i.e. the USD
    {ISAAC_NUCLEUS_DIR}/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda,
    PhysX variant. Its jaws have hand-built box/cylinder colliders that follow the fingers.
    (The previous local USD, so101_new_calib_camera, gave each jaw ONE convex hull of its whole
    mesh; that hull fills the inside of the gripper, so the 6.8 cm apple touched invisible surfaces
    1-2 cm from the visible fingers and "stuck" to them.)
  * spawn / material / colliders / actuators: github.com/isaac-sim/IsaacLabTutorial,
    tasks/place_vial/config/so101/env_cfg.py, PhysX preset:
      - the workshop contact material bound to every robot collider (friction 0.7, "max" combine,
        compliant contact: "rigid PhysX contacts let the vial slip out of the jaws during the lift");
      - only the fixed-jaw (gripper) and moving-jaw colliders are kept;
      - USD-authored (SysID) drive gains, plus the SysID armature / friction / viscous damping
        scaled for PhysX, and the softer PhysX gripper drive;
      - soft joint limits at 98 %.
  Not copied: the tutorial's per-robot calibration of its own workshop follower (elbow inclinometer
  frame shift, 1449-tick gripper span, joint response fits), camera clipping and paint colour.
"""

import math

from isaaclab_assets.robots import so101

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# ---------------------------------------------------------------------------
# Contact material (tutorial: WORKSHOP_CONTACT_MATERIAL)
# ---------------------------------------------------------------------------
WORKSHOP_CONTACT_MATERIAL = PhysxRigidBodyMaterialCfg(
    static_friction=0.7,
    dynamic_friction=0.7,
    restitution=0.0,
    friction_combine_mode="max",
    compliant_contact_stiffness=1.57e5,
    compliant_contact_damping=1.12e3,
    compliant_contact_acceleration_spring=True,
)

# ---------------------------------------------------------------------------
# System-identified joint dynamics and their PhysX scaling (tutorial values)
# ---------------------------------------------------------------------------
SYS_ID_ARMATURE = {
    "shoulder_pan": 0.06762,
    "shoulder_lift": 0.027645,
    "elbow_flex": 0.03772,
    "wrist_flex": 0.050714,
    "wrist_roll": 0.054898,
    "gripper": 0.077625,
}
SYS_ID_JOINT_DAMPING = {  # N m s / rad
    "shoulder_pan": math.degrees(0.0277631095),
    "shoulder_lift": math.degrees(0.00979871475),
    "elbow_flex": math.degrees(0.0139039735),
    "wrist_flex": math.degrees(0.0187076781),
    "wrist_roll": math.degrees(0.028582751),
    "gripper": math.degrees(0.0167301153),
}
SYS_ID_JOINT_FRICTION = {
    "shoulder_pan": 0.347432,
    "shoulder_lift": 0.344793,
    "elbow_flex": 0.41119,
    "wrist_flex": 0.248233,
    "wrist_roll": 0.221761,
    "gripper": 0.083458,
}
PHYSX_JOINT_FRICTION_SCALE = {
    "shoulder_pan": 1.5,
    "shoulder_lift": 1.5,
    "elbow_flex": 1.0,
    "wrist_flex": 1.0,
    "wrist_roll": 1.5,
    "gripper": 2.0,
}
PHYSX_JOINT_VISCOUS_SCALE = {
    "shoulder_pan": 2.0,
    "shoulder_lift": 3.0,
    "elbow_flex": 1.5,
    "wrist_flex": 3.0,
    "wrist_roll": 2.0,
    "gripper": 2.0,
}
PHYSX_JOINT_FRICTION = {n: v * PHYSX_JOINT_FRICTION_SCALE[n] for n, v in SYS_ID_JOINT_FRICTION.items()}
PHYSX_JOINT_DAMPING = {n: v * PHYSX_JOINT_VISCOUS_SCALE[n] for n, v in SYS_ID_JOINT_DAMPING.items()}
PHYSX_GRIPPER_STIFFNESS = 68.2508 * 0.6
"""A softer gripper drive on PhysX reproduces Newton's stall angle (tutorial)."""


def _subset(values: dict[str, float], names: list[str]) -> dict[str, float]:
    return {name: values[name] for name in names}


# ---------------------------------------------------------------------------
# Spawn (tutorial: _spawn_so101, without the per-robot calibration)
# ---------------------------------------------------------------------------
def _remove_non_gripper_colliders(robot_prim) -> None:
    """Keep fixed jaw, moving jaw and camera-mount contacts; retain all link dynamics/visuals (tutorial)."""
    from pxr import Usd, UsdPhysics

    root = robot_prim.GetPath()
    for prim in Usd.PrimRange(robot_prim):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        link = prim.GetPath().MakeRelativePath(root).pathString.split("/", 1)[0]
        if link not in ("gripper", "moving_jaw_so101_v1"):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            prim.RemoveProperty("physics:collisionEnabled")
            prim.RemoveProperty("physics:approximation")


@clone
def _spawn_so101(
    prim_path: str,
    cfg: "SO101SpawnCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the official SO-101, bind the workshop contact material, keep only the gripper colliders."""
    # simulator imports stay inside: the config is imported before Isaac Sim starts
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.materials.physics_materials import spawn_physics_material
    from isaaclab.sim.utils import bind_physics_material

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = prim.GetStage()
    material_path = f"{prim_path}/workshopContactMaterial"
    spawn_physics_material(material_path, WORKSHOP_CONTACT_MATERIAL, stage=stage)
    bind_physics_material(prim_path, material_path, stage=stage)
    _remove_non_gripper_colliders(prim)
    print(f"[SO101] official asset at {prim.GetPath()}: workshop contact material, gripper-only colliders")
    return prim


@configclass
class SO101SpawnCfg(sim_utils.UsdFileCfg):
    """UsdFileCfg subclass so `func` lives on the class, not as a kwarg."""

    func = _spawn_so101


# ---------------------------------------------------------------------------
# Robot articulation (tutorial: SO101_CFG, PhysX preset)
# ---------------------------------------------------------------------------
SO_ARM101_CFG = so101.SO101_CFG.replace(
    spawn=SO101SpawnCfg(
        **{
            **vars(so101.SO101_CFG.spawn),
            "func": _spawn_so101,
            # The asset instances its collision meshes; binding the contact material needs real prims.
            "make_uninstanceable": True,
            "activate_contact_sensors": True,
            "variants": {"Robot": "robot", "Sensor": "sensors", "Physics": "physx"},
        }
    ),
    actuators={
        "arm": so101.SO101_CFG.actuators["usd"].replace(
            joint_names_expr=ARM_JOINTS,
            armature=_subset(SYS_ID_ARMATURE, ARM_JOINTS),
            friction=_subset(PHYSX_JOINT_FRICTION, ARM_JOINTS),
            dynamic_friction=_subset(PHYSX_JOINT_FRICTION, ARM_JOINTS),
            viscous_friction=_subset(PHYSX_JOINT_DAMPING, ARM_JOINTS),
        ),
        "gripper": so101.SO101_CFG.actuators["usd"].replace(
            joint_names_expr=["gripper"],
            armature=_subset(SYS_ID_ARMATURE, ["gripper"]),
            friction=_subset(PHYSX_JOINT_FRICTION, ["gripper"]),
            dynamic_friction=_subset(PHYSX_JOINT_FRICTION, ["gripper"]),
            viscous_friction=_subset(PHYSX_JOINT_DAMPING, ["gripper"]),
            stiffness={"gripper": PHYSX_GRIPPER_STIFFNESS},
        ),
    },
    soft_joint_pos_limit_factor=0.98,
)
"""Official SO-101 (Isaac Lab 3.0.0 asset) with the tutorial's PhysX contact and joint setup."""
