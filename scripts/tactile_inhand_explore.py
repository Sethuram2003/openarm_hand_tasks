# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""In-hand tactile exploration: hold an object in the right hand, turn it, feel it with both hands' fingertips.

The 3D model builds up live in a separate window (Rerun, or a matplotlib window without Rerun). Run it from the
Isaac Lab checkout, like ``isaaclab train`` (``-p`` uses the same Python and Isaac Sim runtime)::

    cd ~/IsaacLab
    uv pip install rerun-sdk                     # once: the live 3D window (else a matplotlib window opens)
    # the cube starts in the right hand
    uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_inhand_explore.py \
        --task OpenarmHandTasks-TactileInHand-Cube-Robot --viz kit
    # the ball, picked up from the table first by the scripted grasp
    uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_inhand_explore.py \
        --task OpenarmHandTasks-TactileInHand-Ball-Robot --viz kit --start table
    # picked up by the trained policy (OpenarmHandTasks-TactileGrasp-Teacher; ``isaaclab play`` exports it)
    uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_inhand_explore.py \
        --task OpenarmHandTasks-TactileInHand-Cube-Robot --viz kit --start table --pickup policy \
        --policy logs/rsl_rl/openarm_hand_tactile_grasp_teacher/<run>/exported/policy.pt

Useful options: ``--live matplotlib|none``, ``--feels_per_turn 3`` (more touches per orientation), ``--turns 4``
(fewer orientations), ``--noise 0`` (perfect taxels), ``--no_markers``, ``--max_steps N``. Results go to
``outputs/tactile_inhand/<task>/<time>/env0/``: contacts (``*_contacts.ply``), the reconstructed surface and the
recognised shape (``*.obj``), all arrays (``map.npz``), the recognised shape with its errors against the true object
and the estimated mass (``summary.json``) and what happened when (``events.json``). Look at them again with
``python scripts/tactile_map_view.py <folder>``.
"""

# Warp captures ``enable_backward`` when a module is created, so it has to be set before importing anything that
# defines Warp kernels (as Isaac Lab's own entry points do).
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.utils import validate  # noqa: E402

from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import openarm_hand_tasks.tasks  # noqa: E402, F401  (registers the tasks)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hold, turn and feel an object with both OpenArm + Wuji hands.")
    parser.add_argument("--task", type=str, default="OpenarmHandTasks-TactileInHand-Cube-Robot", help="Task name.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments (in lockstep).")
    parser.add_argument("--start", choices=["in_hand", "table"], default="in_hand",
                        help="in_hand: the object starts in the right hand; table: pick it up first.")  # fmt: skip
    parser.add_argument("--pickup", choices=["scripted", "policy"], default="scripted",
                        help="With --start table: scripted guarded grasp, or the trained --policy.")  # fmt: skip
    parser.add_argument("--policy", type=str, default=None, help="Exported pick-up policy (exported/policy.pt).")
    parser.add_argument("--feels_per_turn", type=int, default=2, help="Left-hand feels at each wrist turn.")
    parser.add_argument("--turns", type=int, default=None, help="Use only the first N wrist turns (of 8).")
    parser.add_argument("--noise", type=float, default=0.004, help="Taxel force noise std [N] (0: perfect).")
    parser.add_argument("--live", choices=["auto", "rerun", "matplotlib", "none"], default="auto",
                        help="The live 3D window: Rerun if installed, else matplotlib.")  # fmt: skip
    parser.add_argument("--map_device", type=str, default="cpu", help="Device of the map's GP computations.")
    parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many control steps.")
    parser.add_argument("--keep_open", action="store_true", help="Keep simulating (holding) after the exploration.")
    parser.add_argument("--out", type=str, default=os.path.join("outputs", "tactile_inhand"), help="Output folder.")
    parser.add_argument("--no_markers", action="store_true", help="Do not draw the model in the viewer.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable_fabric", action="store_true", default=False, help="Use USD I/O instead of Fabric.")
    add_launcher_args(parser)
    # PhysX task with the Kit viewer by default (pass --viz none for headless runs)
    parser.set_defaults(device=None, visualizer=["kit"])
    args_cli, hydra_args = setup_preset_cli(parser, argv)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def main(argv: list[str] | None = None) -> int:
    args_cli = parse_args(argv)
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    from openarm_hand_tasks.tasks.tactile_inhand import layout as L
    from openarm_hand_tasks.tasks.tactile_inhand.skill import TactileInHandSkill

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    apply_env_overrides(args_cli, env_cfg)
    args_cli.device = env_cfg.sim.device
    if not hasattr(env_cfg, "start_in_hand"):
        raise SystemExit(f"{args_cli.task} is not a TactileInHand task.")
    env_cfg.start_in_hand = args_cli.start == "in_hand"
    try:
        validate(env_cfg)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid environment configuration: {exc}") from None
    if args_cli.pickup == "policy" and args_cli.start == "in_hand":
        print("[WARN] --pickup policy only matters with --start table; the object starts in the hand.")
    out_dir = os.path.join(
        os.path.abspath(args_cli.out), args_cli.task.split(":")[-1], time.strftime("%Y-%m-%d_%H-%M-%S")
    )
    turns = L.PRESENT_TURNS[: args_cli.turns] if args_cli.turns else None

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        with torch.inference_mode():
            obs, _ = env.reset()
            skill = TactileInHandSkill(
                base,
                pickup=args_cli.pickup,
                policy_path=args_cli.policy,
                feels_per_turn=args_cli.feels_per_turn,
                turns=turns,
                noise_std=args_cli.noise,
                live=args_cli.live,
                markers=not args_cli.no_markers,
                map_device=args_cli.map_device,
                seed=args_cli.seed,
            )
        start = "in the right hand" if env_cfg.start_in_hand else f"on the table ({args_cli.pickup} pick-up)"
        print(
            f"[INFO] In-hand tactile exploration of the {env_cfg.object_kind}, starting {start}; live view:"
            f" {skill.view.kind}. Ctrl+C stops and saves."
        )
        sim = base.sim
        steps = 0
        try:
            while sim.is_running():
                if args_cli.max_steps is not None and steps >= args_cli.max_steps:
                    break
                with torch.inference_mode():
                    skill.sense()
                    actions = skill.act(obs)
                    obs, _, terminated, truncated, _ = env.step(actions)
                    resets = (terminated | truncated).cpu().numpy()
                skill.after_step(resets)
                steps += 1
                if skill.finished and not (args_cli.keep_open and skill.done and not skill.reset_seen):
                    break
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted: saving what was mapped so far.")
        with torch.inference_mode():
            skill.finish(out_dir)
        print(f"\n[INFO] Results in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
