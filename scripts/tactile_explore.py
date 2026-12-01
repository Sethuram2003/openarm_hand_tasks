# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tactile mapping: both hands feel a cube and a ball with their fingertips only; watch the 3D map build up.

Run it from the Isaac Lab checkout, like ``isaaclab train`` (``-p`` uses the same Python and Isaac Sim runtime)::

    cd ~/IsaacLab
    # objects held in place (pure shape mapping)
    uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_explore.py \
        --task OpenarmHandTasks-TactileMapping-Robot --viz kit
    # free objects that a touch can push (map + object tracking, tactile SLAM)
    uv run isaaclab -p <openarm_hand_tasks>/scripts/tactile_explore.py \
        --task OpenarmHandTasks-TactileMapping-Free-Robot --viz kit

(or, from this project's own uv environment: ``uv run --extra isaacsim python scripts/tactile_explore.py ...``)

Useful options: ``--strategy systematic`` (fixed touch pattern instead of next-best touch), ``--max_probes 60``,
``--noise ideal`` (perfect sensors), ``--num_envs 8 --viz none`` (many explorations at once, for statistics),
``--max_steps N``. Results go to ``outputs/tactile_mapping/<task>/<time>/env<k>/``: contacts (``*_contacts.ply``),
reconstructed surfaces and recognised shapes (``*.obj``), all arrays (``map.npz``), the recognised shapes with their
errors against the true objects (``summary.json``) and every touch (``probes.json``). Look at them with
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
from openarm_hand_tasks.tactile import TactileNoise  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tactile mapping of a cube and a ball with the OpenArm + Wuji hands.")
    parser.add_argument("--task", type=str, default="OpenarmHandTasks-TactileMapping-Robot", help="Task name.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments (explorations at once).")
    parser.add_argument("--strategy", choices=["active", "systematic"], default="active",
                        help="active: touch where the map is least sure; systematic: fixed pattern.")  # fmt: skip
    parser.add_argument("--max_probes", type=int, default=40, help="Most touches per hand.")
    parser.add_argument("--noise", choices=["default", "ideal"], default="default",
                        help="default: 0.5 mm / 3 deg fingertip sensor noise; ideal: perfect readings.")  # fmt: skip
    parser.add_argument("--track_motion", choices=["auto", "on", "off"], default="auto",
                        help="Estimate object motion (tactile SLAM); auto: on for the Free task.")  # fmt: skip
    parser.add_argument("--map_device", type=str, default="cpu", help="Device of the map's GP computations.")
    parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many control steps.")
    parser.add_argument("--out", type=str, default=os.path.join("outputs", "tactile_mapping"), help="Output folder.")
    parser.add_argument("--no_markers", action="store_true", help="Do not draw the map in the viewer.")
    parser.add_argument("--display_offset", type=float, nargs=3, default=(0.0, 0.0, 0.20),
                        help="Where the floating model is drawn relative to the real object [m].")  # fmt: skip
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
    from openarm_hand_tasks.tasks.tactile_mapping.skill import TactileMappingSkill

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    apply_env_overrides(args_cli, env_cfg)
    args_cli.device = env_cfg.sim.device
    try:
        validate(env_cfg)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid environment configuration: {exc}") from None
    fixed = bool(getattr(env_cfg, "objects_fixed", True))
    track = {"auto": not fixed, "on": True, "off": False}[args_cli.track_motion]
    out_dir = os.path.join(
        os.path.abspath(args_cli.out), args_cli.task.split(":")[-1], time.strftime("%Y-%m-%d_%H-%M-%S")
    )

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        env.reset()
        skill = TactileMappingSkill(
            base,
            strategy=args_cli.strategy,
            max_probes=args_cli.max_probes,
            noise=TactileNoise.ideal() if args_cli.noise == "ideal" else TactileNoise(seed=args_cli.seed),
            track_motion=track,
            map_device=args_cli.map_device,
            seed=args_cli.seed,
            markers=not args_cli.no_markers,
            display_offset=tuple(args_cli.display_offset),
        )
        objects = "held in place" if fixed else "free"
        tracking = "on" if track else "off"
        print(
            f"[INFO] Tactile mapping on {base.num_envs} environment(s), objects {objects}, strategy"
            f" '{args_cli.strategy}', object tracking {tracking}. Ctrl+C stops and saves."
        )
        sim = base.sim
        steps = 0
        try:
            while sim.is_running():
                if args_cli.max_steps is not None and steps >= args_cli.max_steps:
                    break
                with torch.inference_mode():
                    state = skill.sense()
                actions = skill.act(state)
                with torch.inference_mode():
                    _, _, terminated, truncated, _ = env.step(actions)
                    resets = (terminated | truncated).cpu().numpy()
                skill.after_step(resets)
                steps += 1
                if skill.finished:
                    break
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted: saving what was mapped so far.")
        skill.finish(out_dir)
        print(f"\n[INFO] Results in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
