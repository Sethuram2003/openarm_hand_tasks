# openarm_hand_tasks

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `OpenarmHandTasks-Sorting-Robot`
- `OpenarmHandTasks-Arrange-Teacher`, `OpenarmHandTasks-Arrange-Teacher-Play`
- `OpenarmHandTasks-TactileMapping-Robot`, `OpenarmHandTasks-TactileMapping-Free-Robot` (see
  [Tactile mapping](#tactile-mapping-feel-the-shape-of-an-object))

## Tactile mapping: feel the shape of an object

The robot builds a 3D map of a small cube (5 cm) and a ball (6 cm) **by touch alone**, the way a person recognises
what is on a table without looking: no camera and no object poses, only its fingertip sensors and its own joint
angles. The right index fingertip explores the cube and the left one the ball, at the same time. While they work,
the viewer shows the map growing, and at the end the robot says what it felt, e.g. `cube: 5.0 x 5.0 x 5.0 cm` and
`ball: diameter 6.0 cm`.

### Run it

It is an Isaac Lab task like the others (Isaac Sim provides the PhysX physics and the `--viz kit` window), but it
is not trained: the touching skill is an algorithm, so it is started with a script instead of `isaaclab train`.
Run it from the Isaac Lab checkout you train in, through the `isaaclab` CLI's `-p` option (same Python and Isaac
Sim runtime as `isaaclab train`); `OPENARM` is this repository's folder:

```bash
cd ~/IsaacLab
OPENARM=/path/to/openarm_hand_tasks   # where this repo is checked out (on the tactile-mapping branch)

# 1. the two new tasks are registered
uv run isaaclab list_envs | grep TactileMapping

# 2. just look at the scene: robot with pointing hands, cube and ball on the table, arms holding still
uv run isaaclab zero_agent --task OpenarmHandTasks-TactileMapping-Robot --viz kit

# 3. the skill: objects held in place, pure shape mapping
uv run isaaclab -p $OPENARM/scripts/tactile_explore.py --task OpenarmHandTasks-TactileMapping-Robot --viz kit

# 4. free objects that a touch can push: map + object tracking (tactile SLAM)
uv run isaaclab -p $OPENARM/scripts/tactile_explore.py --task OpenarmHandTasks-TactileMapping-Free-Robot --viz kit

# (from this project's own uv environment instead: uv run --extra isaacsim python scripts/tactile_explore.py ...)

# options
#   --strategy systematic      fixed touch pattern instead of "touch where the map is least sure"
#   --max_probes 60            touches per hand (default 40; it stops earlier when the map has converged)
#   --noise ideal              perfect sensors (default: 0.5 mm contact location, 3 deg normal noise)
#   --num_envs 8 --viz none    many explorations at once, headless, for statistics
#   --map_device cuda          run the map's Gaussian-process maths on the GPU

# look at a result afterwards (only needs numpy + matplotlib), or replay how it grew; results are written below
# the folder you run from (here ~/IsaacLab/outputs/tactile_mapping/...)
uv run python $OPENARM/scripts/tactile_map_view.py outputs/tactile_mapping/<task>/<time>/env0
uv run python $OPENARM/scripts/tactile_map_view.py outputs/tactile_mapping/<task>/<time>/env0 --animate --save growth.gif
```

Do not use `isaaclab train` / `play` with these tasks: they have no RL agent configuration.

In the viewer:

| marker | meaning |
|---|---|
| small orange / cyan dots on the objects | contacts felt by the right / left index fingertip |
| floating cloud 20 cm above each object | the reconstructed surface, green = known to 2 mm, yellow = 5 mm, red = still unknown |
| translucent box / ball around the cloud | the recognised shape at its estimated size and pose |
| magenta dot | where a fingertip is being sent |

Every touch is printed with what is being recognised. Results go to
`outputs/tactile_mapping/<task>/<time>/env<k>/`: `object<i>_contacts.ply` (points + normals),
`object<i>_surface.obj` (reconstructed mesh), `object<i>_<cube|ball|...>.obj` (recognised shape), `map.npz` (all
arrays), `summary.json` (recognised shapes and their errors against the true objects) and `probes.json` (every
touch). The `.ply` and `.obj` files open in MeshLab, Blender or Isaac Sim.

### How it works

```
fingertip contact sensors ─▶ sensor model ─▶ exploration agent (per arm) ─▶ fingertip IK action ─▶ robot
   (22 links, PhysX)           (noise)           │  where to touch next           (5-DoF)
                                                 ▼
                                   tactile map (per environment)
                        contacts + free space ─▶ Gaussian-process implicit surface ─▶ mesh + uncertainty
                                              └▶ primitive fits ─▶ "cube 5.0 cm" (also the GP's prior shape)
                                              └▶ object pose tracking (Free task): tactile SLAM
```

* **Touch sensing** (`tasks/tactile_mapping/mdp/tactile.py`). Each Wuji finger has a fingertip-pad collider on
  its `*_tip_sensor_frame` link. Every pad, every distal phalanx and the index middle phalanx carries a PhysX contact
  sensor filtered against the objects, so each sensor reports where it is touched, the normal force and its
  direction. `openarm_hand_tasks/tactile/sensor_model.py` turns that into what a real fingertip sensor gives: the
  contact location in the sensor's own frame, with noise, placed in the world through the fingertip pose from
  forward kinematics. The map never sees the true object poses; they are only used to score the result.
* **Moving the fingertip** (`mdp/fingertip_ik.py`). A custom action term solves 5-DoF differential IK: fingertip
  position plus finger direction, with the hand's roll left free and the arm's redundancy pulling it towards the
  start pose. Forcing a full 6-DoF pose made most approach directions unreachable for this arm. The robot links
  have gravity off (ideal gravity compensation, as a torque-controlled arm does), so the IK does not sag.
* **The skill** (`openarm_hand_tasks/tactile/explorer.py`). Each arm (1) searches its 8 x 8 cm patch of table with
  slanted fingertip sweeps until it bumps into something, (2) pokes around the first contact from a few
  directions, then (3) asks the map which reachable surface point it is least sure about and touches there next
  (next-best touch), until the surface is known to 1.5 mm or the touch budget is spent. Every touch is a guarded
  move: approach slowly, stop on first contact (creep on gently until the reading is clear), average the reading,
  retract. Paths that touched nothing are stored as free space, like the free cells of an occupancy-grid SLAM map.
  Approach directions are limited to what the reachability study showed this arm can do (25-70 deg below the
  horizontal, +-30 deg heading, see `tasks/tactile_mapping/layout.py`).
* **The map** (`openarm_hand_tasks/tactile/mapper.py`, `gpis.py`, `shapes.py`). Contacts are grouped into objects.
  Each object's shape is a Gaussian-process implicit surface fitted to the contacts, the contact normals and the
  free space; it gives the surface, its normals and how uncertain every part of it is (what drives step 3). In
  parallel, a sphere, a box and a cylinder are fitted, and the best one (by a BIC-like score, rejecting fits that
  would occupy free space) names the object and becomes the GP's prior shape. Sides the finger cannot reach, like
  the far side, are then completed like a person would assume them, while staying marked uncertain.
* **Tactile SLAM** (Free task). A touch can push a free object. When a new contact contradicts a part of the map that
  is already certain, the object's pose on the table (x, y, yaw) is re-estimated by aligning the new contacts with
  the implicit surface (Gauss-Newton with a small-motion prior). The map is object-centric, so it moves with the
  object instead of smearing.

### Validate it

The first run should show, in the console and in `summary.json`:

1. both arms move from their start pose to their object and back after every touch (`probe N (search|init|active)`),
2. contacts appear as dots on the objects (`... contacts` growing), mostly `contact` outcomes in `probes.json`,
3. a final report like `object 0: cube: 5.0 x 5.0 x 5.0 cm ... -> true cube, size error ..., surface error ...`
   and `object 1: ball: diameter 6.0 cm ... -> true ball`. With exact contacts the map algorithm recovers these
   shapes to well under 1 mm; in PhysX expect errors of a few millimetres (contact offsets of the pad collider,
   sensor noise), and less coverage of the sides the fingertip cannot reach (`touched_fraction`).

What to check if it does not:

| symptom | likely cause / where to look |
|---|---|
| an arm does not move, or oscillates | `mdp/fingertip_ik.py` gains (`damping`, `posture_gain`, `max_joint_step` in `FingertipIKActionCfg`); a fingertip target out of reach shows as `unreachable` probes |
| arms move but `touched-unmapped` / no contacts | the sensors: `activate_contact_sensors=True` on the robot spawn, sensor prim paths in `mdp/tactile.py`, `TOUCH_THRESHOLD` in `skill.py` |
| many `miss` outcomes | objects outside the search patch (`CUBE_REGION`, `BALL_REGION`, `SEARCH_HALF` in `layout.py`) |
| the ball rolls away (Free task) | `angular_damping` of the ball in `env_cfg.py`; slower `probe_speed` in `ExplorerConfig` |

### Tuning and research knobs

* `tasks/tactile_mapping/layout.py`: object sizes and placement, the pointing hand, the start pose, the approach cone.
* `ExplorerConfig` (`tactile/explorer.py`): strategy, touch budget, speeds, stop criterion (`stop_std`), candidates.
* `GPISConfig` (`tactile/gpis.py`): length scale, noise levels, free-space weight. `MapConfig` (`tactile/mapper.py`):
  clustering, shape prior on/off (`use_shape_prior`), object tracking.
* `TactileNoise` (`tactile/sensor_model.py`): sensor localisation/normal noise, force threshold, dropout, kinematic
  error, to study robustness.

`openarm_hand_tasks.tactile` does not import Isaac Lab: the same map and exploration code can run on the real
OpenArm + Wuji hands, fed with real fingertip readings and forward kinematics.

## Implement the Task

This project contains task scaffolding. Before running or training, replace `MISSING` configuration values and
implement functions that raise `NotImplementedError`. Define the scene and robot assets, physics and timing,
action and observation spaces, rewards, termination conditions, and reset behavior. Manager-based task terms live
in the family's `mdp` package. Define assets in the scene configuration; direct environments inherit scene creation
from the framework. If AMP is selected, implement reference-motion collection as well. Direct AMP tasks must also
update observation history and supply `self.extras["amp_obs"]` on every step.

Registrations and agent configurations are provided so you can build on the same structure as the runnable example.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/openarm_hand_tasks/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/robot`. Add another robot by
creating a sibling of `config/robot`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/openarm_hand_tasks/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from openarm_hand_tasks.assets import OPENARM_HAND_TASKS_ASSETS_DIR

robot_usd_path = OPENARM_HAND_TASKS_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `openarm_hand_tasks.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
