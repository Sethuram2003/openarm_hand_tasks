# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""NVIDIA SimReady artery forceps (straight hemostat, instrument_artery_forceps_b01, CC-BY-4.0) as an articulation.

As shipped (read from the USD, kept unchanged for now): two rigid halves, handleRight_01_obj_00 and
handleLeft_01_obj_00, joined by the revolute joint joint_handleLeft_01_joint_00 about z at the box lock;
limits -130 .. +8 deg (the model's rest pose has the jaws about 9 deg open, +8 deg closes them); SDF mesh
collision; 0.263 kg in total; the ratchet teeth are in the mesh only. 18.6 x 9.4 x 0.5 cm, origin at the centre
of its underside, rings on the +x side.

Added here: the articulation root. The file has none, so Isaac Lab could not load it as an articulation;
articulation_props_create_if_missing applies UsdPhysics.ArticulationRootAPI to the spawned prim only.
The hinge is passive (no drive).
"""

from isaaclab_physx.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from openarm_hand_tasks.assets import ARTERY_FORCEPS_USD

FORCEPS_HINGE = "joint_handleLeft_01_joint_00"

ARTERY_FORCEPS_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/ArteryForceps",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ARTERY_FORCEPS_USD),
        # key "" = the spawned prim itself. A bare fragment reaches every prim below it as well, and with
        # create_if_missing each of those would become an articulation root.
        articulation_props={"": [PhysxArticulationCfg(enabled_self_collisions=False)]},
        articulation_props_create_if_missing=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={FORCEPS_HINGE: 0.0}),
    actuators={
        "hinge": ImplicitActuatorCfg(joint_names_expr=[FORCEPS_HINGE], stiffness=0.0, damping=0.0),
    },
)
"""Artery forceps lying as modelled. The scene sets the root pose."""
