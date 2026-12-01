<div align="center">

# OpenArm Hand Tasks

### Teaching a two-handed robot to *feel* what it holds

Bimanual dexterous manipulation and **touch-only 3D perception** for the
[OpenArm](https://github.com/enactic/openarm) robot with two **Wuji Hand 2.2** hands, built on
[NVIDIA Isaac Lab 3.0](https://github.com/isaac-sim/IsaacLab).

[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics](https://img.shields.io/badge/physics-Isaac%20Sim%20PhysX-76B900?logo=nvidia&logoColor=white)](https://docs.isaacsim.omniverse.nvidia.com)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![RL](https://img.shields.io/badge/RL-rsl__rl%20PPO-orange)](https://github.com/leggedrobotics/rsl_rl)
[![Live view](https://img.shields.io/badge/live%20view-Rerun-FF6B35)](https://rerun.io)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

<img src="docs/media/inhand_demo.webp" width="900" alt="The right hand holds a cube while the left hand closes its five fingertips around it; on the right, the 3D model built from touch alone"/>

*The right hand holds a 5 cm cube and turns it. The left hand closes all five fingertips around it. On the right is
the 3D model the robot builds **from touch alone**, live: no camera, no object pose. The surface turns from red
(guessed) to green (known to 2 mm), and the summary reads "cube: 5.0 × 5.1 × 5.3 cm, weight on the fingertips 98 g".*

</div>

---

## Highlights

- 🖐️ **Two hands, ten fingertips, two IMUs.** The robot holds an object in its right hand, turns it with its wrist
  and explores it with the five fingertips of its left hand. Every pad and both wrist IMUs feed one 3D model.
- 🧠 **Tactile SLAM.** Touches become a probabilistic 3D map: a Gaussian-process implicit surface with uncertainty,
  plus shape recognition ("cube 5.0 cm", "ball 6.0 cm"). When an object moves, its pose is re-estimated from the
  touches themselves.
- ⚖️ **It feels the weight too.** With the object held still, the fingertip forces (normal + shear) and the IMU's
  "down" give its mass. In the recorded PhysX run it read **100 g for the 100 g cube**.
- 📡 **Real sensor format.** The simulated fingertips produce what the real Wuji Hand 2.2 streams
  (`wuji_msgs/FingertipTactile`: a 3-axis force per sensing point) and are decoded like real readings. The perception
  code never touches simulator internals, so it can run on the real hand unchanged.
- 🤖 **RL pick-up with touch.** An Isaac Lab task trains the right hand to pick the object up. Its rewards pay for a
  lift only while the fingertip pads actually hold the object.
- 📺 **See it think.** A live [Rerun](https://rerun.io) window shows the contacts per finger, the surface coloured by
  certainty, the recognised shape, all ten fingertip forces and both IMUs, with a timeline you can scrub.
- 🏥 **Sterile-processing scenes.** NVIDIA SimReady artery forceps and a sterilizing container, plus an RL task that
  places four forceps into the container.

## Demo

<!--
  Full run (4x speed): open this README in the GitHub editor and drag `openarm_hand_demo_github.mp4` onto this
  comment. GitHub uploads it and inserts a https://github.com/user-attachments/assets/... link, which plays inline.
-->

**The model building up over one run.** Snapshots of the live window in Isaac Sim with PhysX, cube starting in the hand:

<img src="docs/media/inhand_model_growth.jpg" width="100%" alt="Four stages of the tactile model: 18, 44, 86 and 134 contacts"/>

| simulated time | phase | contacts | recognised as | fit error (rms) | weight on the fingertips |
|---:|---|---:|---|---:|---:|
| 13 s | turn 1 of 8, feeling from the left | 18 | cube 5.0 × 5.2 × 5.1 cm | 1.0 mm | 98 g |
| 30 s | turn 2 of 8, feeling from the left | 44 | cube **5.0 × 5.0 × 5.0 cm** | 1.5 mm | 99 g |
| 69 s | turn 4 of 8, feeling from the left-back | 86 | cube 5.0 × 5.1 × 5.1 cm | 1.2 mm | 99 g |
| 118 s | turn 6 of 8, left hand home | 134 | cube 5.0 × 5.1 × 5.1 cm | 1.8 mm | **100 g** |
| *truth* | | | *cube 5.0 × 5.0 × 5.0 cm* | | *100 g* |

**Both windows during the run.** Left: Isaac Sim, the robot with the contacts drawn on the cube and the model
floating above it. Right: Rerun with the model, the ten fingertip-force and two IMU traces, and the summary.

<img src="docs/media/inhand_screen.jpg" width="100%" alt="Isaac Sim and Rerun side by side"/>

## The idea

**Close your eyes and pick up an object.** Within a few seconds you know it is a cube, roughly how big, and that it
is lighter than it looks. You did it by holding the object steady in one hand, turning it, and running the fingers
of the other hand over it. Psychologists call these movements *exploratory procedures*: enclosing the object,
following its contours, weighing it (Lederman & Klatzky, 1987). This project gives a robot the same ability, using
the same strategy.

Why bother, when robots have cameras?

- **Vision is weakest exactly where manipulation happens.** Once an object is in the hand, the fingers hide most of
  it. Polished steel (surgical instruments), glass and black plastic are hard for depth cameras, and lighting,
  clutter and reflections make things worse. Touch measures geometry directly, at the contact, in the hand's own
  frame.
- **Touch is a range sensor that works at zero distance.** Each fingertip contact says "the surface is *here* and it
  faces *this way*". A fingertip path that touches nothing says "there is no object *here*". These are exactly the
  measurements a mobile robot uses to build a map with SLAM: hits and free space. So the map is built the same way.
  A Gaussian process turns the touches into a continuous surface with uncertainty, like an occupancy map's
  "unknown" cells. A recognised primitive fills in the sides not yet touched, the way you assume the hidden face of
  a box is flat. When a touch pushes the object, or it slips in the hand, the object's pose is re-estimated from the
  touches themselves.
- **Two hands make it tractable.** The holding hand provides a stable reference: the object moves rigidly with it,
  so the map stays fixed while the wrist turns the object. The feeling hand can then reach every side in turn. The
  wrist IMU says which way is down and, with the fingertip forces, how heavy the object is.

The result is a robot that can answer *"what am I holding, how is it oriented, and how heavy is it?"* without
looking.

## Why it matters for robotics

- **Manipulation under occlusion.** Knowing an object's shape and pose *in the hand* is the prerequisite for in-hand
  reorientation, regrasping, insertion and placing. Touch-based estimates keep working when cameras are blocked.
- **Healthcare logistics and sterile processing.** The scenes in this repository come from sorting surgical
  instruments into sterilization containers. Shiny, thin steel instruments are hard to see, and verifying an
  instrument by touch (shape, closed or open, seated or not) is a natural next step.
- **Unknown objects.** Building a model on the fly lets a robot handle objects it has never seen, with no CAD
  model, and tells it which parts it is still unsure about.
- **Data for tactile learning.** The simulation produces Hand 2.2-format tactile data at scale, with ground truth
  for every touch. The RL tasks already put fingertip forces and IMU readings in the policy's observations.
- **A path to the real robot.** The perception library (`openarm_hand_tasks.tactile`) has no simulator imports. Fed
  with the real hand's `FingertipTactile` messages and the arm's forward kinematics, the same code runs on hardware.
- **A research platform.** Sensor model, map, shape recognition, exploration strategy and policies are separate
  modules, so each can be swapped and compared, for example a learned exploration policy against next-best touch.

## What's inside

| Task ID | What it does | How it runs |
|---|---|---|
| `OpenarmHandTasks-TactileInHand-Cube-Robot`<br>`OpenarmHandTasks-TactileInHand-Ball-Robot` | **Hold, turn, feel.** The right hand holds the object (or picks it up first), turns it through 8 wrist orientations; at each one the left hand feels it from 2 directions. All 10 pads and both IMUs build the model, shown live. | `scripts/tactile_inhand_explore.py` (scripted skill) |
| `OpenarmHandTasks-TactileGrasp-Teacher`<br>`OpenarmHandTasks-TactileGrasp-Teacher-Play` | **RL pick-up.** The right hand picks a cube or a ball up from the table and carries it to a commanded point; lift and carry only pay while the fingertip pads hold the object. | `isaaclab train` / `isaaclab play` (rsl_rl PPO) |
| `OpenarmHandTasks-TactileMapping-Robot` | **Table-top tactile mapping.** Both index fingertips search the table, find a fixed cube and ball, and touch where the map is least sure next. | `scripts/tactile_explore.py` (scripted skill) |
| `OpenarmHandTasks-TactileMapping-Free-Robot` | The same with free objects that a touch can push: map **and** object pose (tactile SLAM). | `scripts/tactile_explore.py` |
| `OpenarmHandTasks-Arrange-Teacher`<br>`OpenarmHandTasks-Arrange-Teacher-Play` | **Sterile processing.** Place four closed artery forceps into the sterilizing container, one after another, at human speed. | `isaaclab train` / `isaaclab play` (rsl_rl PPO) |
| `OpenarmHandTasks-Sorting-Robot` | The sorting scene: robot at the lab table with artery forceps and an open sterilizing container (task terms are placeholders). | `isaaclab zero_agent` |

The robot is one articulation: two 7-DoF OpenArm arms and two 20-joint Wuji Hand 2.2 hands, 123 bodies and 54
joints. Arm drives come from Isaac Lab's OpenArm configuration and hand drives from Wuji's own Isaac Lab
configuration ([wuji-isaaclab](https://github.com/wuji-technology/wuji-isaaclab)).

## How it works

```mermaid
flowchart LR
    subgraph SIM["Isaac Lab 3.0 · PhysX"]
        PADS["10 fingertip pads<br/>contact point, normal + shear force"]
        IMU["2 wrist IMUs<br/>accelerometer + gyroscope"]
        ENC["joint encoders<br/>forward kinematics"]
    end
    PADS --> H22["Hand 2.2 sensor model<br/>force per sensing point + noise"]
    H22 --> DEC["decode like the real hand<br/>centre of pressure, normal, force"]
    DEC --> FRAME["object frame<br/>= holding hand's frame"]
    ENC --> FRAME
    IMU --> MON["IMU monitor<br/>still, up, jolts"]
    MON --> CHECK["weight + slip checks"]
    FRAME --> MAP["tactile map<br/>contacts + free space"]
    CHECK --> MAP
    MAP --> GP["Gaussian-process implicit surface<br/>shape + uncertainty"]
    MAP --> SHAPE["primitive fits<br/>sphere, box, cylinder"]
    SHAPE -. prior shape .-> GP
    GP --> VIEW["live view<br/>Rerun + viewer markers"]
    SHAPE --> VIEW
    DEC --> PLAN["choreography<br/>pick up, turn, feel"]
    PLAN --> ACT["arm IK + guarded<br/>finger closing"]
    ACT --> SIM
```

### The hand's senses (simulated like the real Hand 2.2)

- **Fingertip pads.** The real Hand 2.2 has a tactile module on each of its five fingertip pads and nowhere else. It
  streams `wuji_msgs/FingertipTactile`: a 3-axis force at every sensing point (normal + shear), plus total force and
  temperature. In simulation, each pad link (`*_tip_sensor_frame`) carries a PhysX contact sensor filtered against
  the object. `tactile/hand22.py` spreads that contact over the pad's sensing points with noise: by default 20 points
  on a capsule fitted to the pad's collider, configurable. It then **decodes** the reading the way a real one would
  be decoded: centre of pressure, surface normal and force. The map only ever sees decoded readings. The left
  hand's pad frames are mirror images of the right hand's, and the model handles both.
- **Wrist IMUs.** These are Isaac Lab IMUs on `*_wrist_imu_frame`: an accelerometer that includes gravity, and a
  gyroscope, like the real 6-axis IMU. They detect when the hand is still, which way is up (and so the object's
  weight from the fingertip forces), and jolts.

### In-hand exploration: hold, turn, feel

1. **Pick-up (optional).** Either a scripted guarded grasp or the trained policy. The scripted grasp reaches above
   the known spot, descends, closes each finger until its pad feels the object, squeezes and lifts.
2. **Present.** The object is carried to a presentation point in front of the robot.
3. **Turn.** There are 8 wrist orientations (roll 25–70°, pitch −30° to +30°), with the object kept at the same point.
4. **Settle and weigh.** The robot waits until the holding wrist's IMU is still, then weighs the object.
5. **Feel.** Two feels per turn, from the left, back, back-left, above or below. Each feel:
   - goes round the object to a standoff,
   - approaches until a pad touches,
   - closes all five fingers until each pad touches,
   - releases and backs off.
6. **Map.** All contacts from both hands, plus free space taken from the inside of every pad, go into the map in
   the holding hand's frame. The model refits about once a second.

The poses (grasp, presentation, feel) were solved offline by forward and inverse kinematics on the robot's joints
and checked against the hand's collision meshes:

- In the starting grasp, the four holding pads just touch the object (0.2 mm), and every other hand link stays at
  least 0.5 mm clear.
- Every finger keeps room to squeeze.
- Every feel pose is reachable with joint margin.

**Slip.** A firm grip is the main defence; the rest is a safety net:

- Shear force close to the friction limit on a holding pad makes the grip tighter.
- A holding pad losing its contact, or left-hand touches that contradict the parts of the model already known well,
  suspend mapping.
- The held-back touches are then registered to the model in 6-DoF, which corrects the object's pose in the hand.

### Table-top tactile mapping

- **Probing.** Each index fingertip is driven by a 5-DoF fingertip IK action: position plus finger direction, with
  the roll left free. Its arm has 11 contact-sensing links: 5 pads, 5 distal phalanges and the index middle
  phalanx.
- **Exploration.** Each arm:
  1. sweeps its patch of table until it bumps into something,
  2. pokes around the first contact,
  3. then repeatedly touches the reachable surface point the map is least sure about (*next-best touch*), until the
     surface is known to 1.5 mm or the budget is spent.
- **Every touch is a guarded move:** approach slowly, stop on contact, creep gently until the reading is clear,
  retract. Paths that touched nothing are stored as free space.
- **Free objects** (`-Free-` task). When a contact contradicts a confident part of the map, the object's pose on the
  table (x, y, yaw) is re-estimated by aligning the new contacts with the surface.

### The map (`openarm_hand_tasks.tactile`)

- **Gaussian-process implicit surface.** Built from the contacts, their normals and free space, using a Matérn-5/2
  kernel and a shape-prior mean. It gives the surface, its normals and its uncertainty everywhere. The mesh is
  extracted with marching tetrahedra.
- **Shape recognition.** Sphere, box and cylinder fits, in any orientation for objects held in the hand. The best
  one is chosen by a BIC-like score that rejects shapes which would fill free space. Box axes come from a fit that
  lines the touch normals up with three perpendicular axes, so a cube touched on all six sides is found as reliably
  as one touched on two.
- **Implementation.** Everything is numpy + torch, runs on the CPU or GPU, and works inside Isaac Lab's
  `torch.inference_mode()`.

### RL pick-up policy (`OpenarmHandTasks-TactileGrasp-Teacher`)

- **Scene.** 1024 environments; a cube in half of them and a ball in the other half; random spot and turn; friction
  and mass randomised; 8 s episodes at 50 Hz control.
- **Actions (27).** Relative joint targets for the right arm (7) and the right hand (20). The left arm is parked.
- **Observations (127, teacher).** Right arm and hand joints, the five pad forces and contacts, the wrist IMU, the
  exact object pose and velocity, the grasp point relative to the object, the goal, and the last action.
- **Rewards.** Isaac Lab's lift recipe: reach 1, lift 15, carry to the goal 16 (coarse) + 5 (fine), with smoothness
  penalties that grow over training. Lift and carry **only pay while the thumb pad and another fingertip pad press on
  the object**, so knocking the object into the air earns nothing. A little reward goes to pad contact by itself.
- **Use in the demo.** The exported policy drops straight into the in-hand exploration (`--pickup policy`). The
  right hand's action terms and observations are identical in both tasks.

### Arrange teacher (`OpenarmHandTasks-Arrange-Teacher`)

- Four closed artery forceps start beside the container.
- The right hand fills the right half and the left hand the left half, two slots each, far row first, the sides
  alternating.
- Lift-style shaping leads over the rim into the slot, with a placement bonus and penalties for disturbing the
  others.
- Joint speeds are limited to those of a person, and hand speeds above 0.5 m/s are penalised.
- Teacher observations use the exact simulator state.

## Results

| Run | Object | Result |
|---|---|---|
| **Isaac Sim / PhysX**, in-hand exploration (the demo above) | 5 cm cube, 100 g | recognised as a cube after 1 turn. **5.0 × 5.0 × 5.0 cm at 44 contacts**, 5.0 × 5.1 × 5.1 cm at 134 contacts. Weight on the fingertips 98–100 g. |
| Offline geometric check, robot kinematics + exact objects (no PhysX) | 5 cm cube | 49.9 × 48.9 × 50.9 mm, axes within 0.3°, surface error 1.2 mm, 94 contacts |
| same | 6 cm ball | radius 29.6 mm, surface error 0.7 mm, 81 contacts |

The recorded run took about 14 minutes for 118 s of simulated time, roughly 7× slower than real time. Most of the
overhead is the model refitting every second while it renders. Training curves for the two RL tasks are not
included yet.

## Getting started

### Requirements

- Linux with an NVIDIA RTX GPU (the demo was recorded on Ubuntu); the uv lock also targets Linux aarch64 and
  Windows x86_64.
- An [Isaac Lab 3.0](https://github.com/isaac-sim/IsaacLab) source checkout, with Isaac Sim for PhysX and the Kit viewer.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git LFS](https://git-lfs.com) (the USD assets
  are stored with LFS).

### Install

```bash
git clone https://github.com/Sethuram2003/openarm_hand_tasks.git
cd openarm_hand_tasks
git lfs install && git lfs pull          # robot, instruments, table USD files
```

Then use one of these:

```bash
# A) this project's own environment. pyproject.toml expects the Isaac Lab checkout at ../../IsaacLab
#    (edit [tool.uv.sources] if yours is elsewhere)
uv sync --extra isaacsim
uv run --extra isaacsim isaaclab list_envs | grep OpenarmHandTasks

# B) or install it into the Isaac Lab environment you already work in, and run everything from there
#    (all examples below do this)
cd ~/IsaacLab
uv pip install -e /path/to/openarm_hand_tasks
uv run isaaclab list_envs | grep OpenarmHandTasks
```

For the live 3D window, install Rerun once into the same environment: `uv pip install rerun-sdk`. Without it, a
matplotlib window opens instead.

## Usage

All commands run from the Isaac Lab checkout. `OPENARM` is this repository's folder.

```bash
cd ~/IsaacLab
OPENARM=/path/to/openarm_hand_tasks
```

### In-hand exploration: hold, turn, feel

```bash
# the cube starts in the right hand: 8 turns x 2 feels, about 150 s of simulated time
uv run isaaclab -p $OPENARM/scripts/tactile_inhand_explore.py --task OpenarmHandTasks-TactileInHand-Cube-Robot --viz kit

# the ball, picked up from the table first by the scripted grasp
uv run isaaclab -p $OPENARM/scripts/tactile_inhand_explore.py --task OpenarmHandTasks-TactileInHand-Ball-Robot --viz kit \
    --start table

# picked up by the trained policy (see "RL pick-up" below)
uv run isaaclab -p $OPENARM/scripts/tactile_inhand_explore.py --task OpenarmHandTasks-TactileInHand-Cube-Robot --viz kit \
    --start table --pickup policy --policy logs/rsl_rl/openarm_hand_tactile_grasp_teacher/<run>/exported/policy.pt
```

<details>
<summary><b>Options</b> of <code>tactile_inhand_explore.py</code></summary>

| option | default | meaning |
|---|---|---|
| `--start in_hand\|table` | `in_hand` | the object starts in the right hand, or on the table to be picked up first |
| `--pickup scripted\|policy` | `scripted` | with `--start table`: the scripted guarded grasp or the trained policy |
| `--policy PATH` | none | the exported pick-up policy (`exported/policy.pt`) |
| `--turns N` | 8 | use only the first N wrist turns |
| `--feels_per_turn N` | 2 | left-hand feels at each turn |
| `--noise STD` | 0.004 | force noise per sensing point [N]; 0 gives perfect taxels |
| `--live auto\|rerun\|matplotlib\|none` | `auto` | the live 3D window |
| `--keep_open` | off | keep simulating after the model is done (handy for recording) |
| `--no_markers` | off | do not draw the model in the Isaac Sim viewer |
| `--map_device cpu\|cuda` | `cpu` | where the Gaussian-process maths runs |
| `--max_steps N`, `--seed N`, `--out DIR` | | stop early, random seed, output folder |

</details>

**What you see.** The live window works in the object frame, so the model stays still while the hand turns:

| Rerun entity | meaning |
|---|---|
| `object/contacts` | every touch, coloured by finger (right hand warm colours, left hand cool) |
| `object/surface` | the reconstructed surface: green = known to 2 mm, yellow = 5 mm, red = guessed |
| `object/shape` | the recognised shape as a wireframe; `summary` gives its size, contacts and weight |
| `object/up_from_imu` | "up" as the holding wrist's IMU measures it |
| `plots/fingertip_force/<hand>/<finger>`, `plots/imu/...` | all ten pad forces and both IMUs over time |
| `events` | what the robot is doing: turns, feels ("5 of 5 fingertips touched"), weighing, slip |

In Isaac Sim, contacts are drawn on the real object (orange: right hand, cyan: left hand), and the model floats 16 cm
above it, turning with it.

### Table-top tactile mapping

```bash
# objects held in place: pure shape mapping
uv run isaaclab -p $OPENARM/scripts/tactile_explore.py --task OpenarmHandTasks-TactileMapping-Robot --viz kit

# free objects that a touch can push: map + object tracking (tactile SLAM)
uv run isaaclab -p $OPENARM/scripts/tactile_explore.py --task OpenarmHandTasks-TactileMapping-Free-Robot --viz kit

# just look at the scene (arms hold still)
uv run isaaclab zero_agent --task OpenarmHandTasks-TactileMapping-Robot --viz kit
```

<details>
<summary><b>Options</b> of <code>tactile_explore.py</code></summary>

| option | default | meaning |
|---|---|---|
| `--strategy active\|systematic` | `active` | touch where the map is least sure, or a fixed pattern |
| `--max_probes N` | 40 | touches per hand (it stops earlier once the map has converged) |
| `--noise default\|ideal` | `default` | 0.5 mm contact location and 3° normal noise, or perfect sensors |
| `--track_motion auto\|on\|off` | `auto` | estimate object motion (on for the Free task) |
| `--num_envs N --viz none` | 1 | many explorations at once, headless, for statistics |
| `--map_device`, `--max_steps`, `--out`, `--no_markers`, `--display_offset`, `--seed` | | as above |

</details>

The markers in Isaac Sim:

- small orange and cyan dots: the contacts of the right and left index fingertips
- a floating cloud 20 cm above each object: the reconstructed surface, coloured by certainty
- a translucent shape: the recognised primitive
- a magenta dot: where a fingertip is being sent

### RL pick-up

```bash
# quick check that it builds and runs (a few iterations, with the viewer)
uv run isaaclab train --rl_library rsl_rl --task OpenarmHandTasks-TactileGrasp-Teacher --num_envs 16 --viz kit --max_iterations 5

# the real run, headless
uv run isaaclab train --rl_library rsl_rl --task OpenarmHandTasks-TactileGrasp-Teacher --num_envs 1024 --viz none
uv run tensorboard --logdir logs/rsl_rl/openarm_hand_tactile_grasp_teacher

# watch a checkpoint; this also exports logs/rsl_rl/openarm_hand_tactile_grasp_teacher/<run>/exported/policy.pt
uv run isaaclab play --rl_library rsl_rl --task OpenarmHandTasks-TactileGrasp-Teacher-Play --viz kit --checkpoint latest
```

**What to watch in TensorBoard.** Rewards should rise in roughly this order:

1. `Episode_Reward/reaching`
2. `pad_contact` and `grasping`
3. `lifting`
4. `goal_tracking` and `goal_tracking_fine`

Meanwhile `Episode_Termination/object_dropped` should fall, `Train/mean_episode_length` should approach 400 steps
(8 s), and `Metrics/object_pose/position_error` should fall. If `lifting` stays at zero while `grasping` is high,
the hand is pinching without lifting: raise the `lifting` weight or lower its `minimal_height`.

### Arrange the forceps, and the sorting scene

```bash
uv run isaaclab train --rl_library rsl_rl --task OpenarmHandTasks-Arrange-Teacher --num_envs 512
uv run isaaclab play --rl_library rsl_rl --task OpenarmHandTasks-Arrange-Teacher-Play --viz kit --checkpoint latest

uv run isaaclab zero_agent --task OpenarmHandTasks-Sorting-Robot --viz kit
```

### Results on disk

Each exploration writes `outputs/<tactile_inhand|tactile_mapping>/<task>/<time>/env<k>/` below the folder you run from:

| file | content |
|---|---|
| `object<i>_contacts.ply` | every contact with its normal |
| `object<i>_surface.obj` | the reconstructed surface mesh |
| `object<i>_<cube\|ball\|...>.obj` | the recognised shape |
| `map.npz` | all arrays (contacts, forces, which finger, free space, surface, pose history) |
| `summary.json` | recognised shape and its errors against the true object, estimated mass, slip corrections |
| `events.json` / `probes.json` | what happened when (in-hand) / every touch (table-top) |

The `.ply` and `.obj` files open in MeshLab, Blender or Isaac Sim. Replay how a map grew (numpy + matplotlib only):

```bash
uv run python $OPENARM/scripts/tactile_map_view.py outputs/tactile_mapping/<task>/<time>/env0
uv run python $OPENARM/scripts/tactile_map_view.py outputs/tactile_mapping/<task>/<time>/env0 --animate --save growth.gif
```

<details>
<summary><b>Recording both windows</b> (Ubuntu, X11) the way the demo was made</summary>

```bash
sudo apt install -y ffmpeg x11-utils wmctrl
# start the exploration with --keep_open, put Isaac Sim and Rerun side by side (wmctrl -l lists the window titles)
W=$(xdpyinfo | awk '/dimensions/{split($2,a,"x"); print a[1]}'); H=$(xdpyinfo | awk '/dimensions/{split($2,a,"x"); print a[2]}')
wmctrl -r "Isaac" -b remove,maximized_vert,maximized_horz; wmctrl -r "Isaac" -e 0,0,0,$((W/2)),$H
wmctrl -r "Rerun" -b remove,maximized_vert,maximized_horz; wmctrl -r "Rerun" -e 0,$((W/2)),0,$((W/2)),$H
# record with the GPU encoder; press q to stop
ffmpeg -f x11grab -framerate 30 -video_size $(xdpyinfo | awk '/dimensions/{print $2}') -draw_mouse 0 -i $DISPLAY \
  -c:v h264_nvenc -preset p7 -tune hq -rc vbr -cq 18 -b:v 0 -pix_fmt yuv420p -movflags +faststart demo.mp4
```

In Rerun, File → Save recording writes a `.rrd` file that replays the whole model build-up later (`rerun file.rrd`).

</details>

## Project structure

```
openarm_hand_tasks/
├── scripts/
│   ├── tactile_inhand_explore.py   # hold-turn-feel exploration + live window
│   ├── tactile_explore.py          # table-top tactile mapping
│   ├── tactile_map_view.py         # view / animate saved maps (numpy + matplotlib)
│   └── list_envs.py
├── src/openarm_hand_tasks/
│   ├── assets/                     # OpenArm + Wuji Hand 2.2 USD, SimReady forceps and container, lab table
│   ├── tactile/                    # simulator-free tactile perception (numpy + torch)
│   │   ├── hand22.py               #   Wuji Hand 2.2 fingertip readings and wrist IMU: simulate, decode, monitor
│   │   ├── gpis.py                 #   Gaussian-process implicit surfaces
│   │   ├── shapes.py               #   sphere / box / cylinder recognition
│   │   ├── mapper.py               #   object-centric tactile map, tactile SLAM
│   │   ├── explorer.py             #   next-best-touch exploration (table-top)
│   │   ├── live_view.py            #   Rerun / matplotlib live window
│   │   ├── evaluation.py           #   scoring against the true objects (simulation only)
│   │   └── surface.py, geometry.py, sensor_model.py, io.py
│   └── tasks/
│       ├── tactile_inhand/         # in-hand exploration + RL pick-up: layout, sensors, skill, configs
│       ├── tactile_mapping/        # table-top mapping: fingertip IK action, 22 tactile links, skill
│       ├── arrange/                # RL: forceps into the sterilizing container
│       └── sorting/                # the lab scene: robot, table, forceps, container
├── tests/test_registration.py      # every task registers with valid entry points
└── docs/media/                     # README images
```

Task families follow Isaac Lab's layout. Task-wide MDP terms live in `mdp/`; scenes, registrations and agent
configurations live in `config/robot/`; geometry derived offline lives in `layout.py`.

## Development

```bash
uv run pytest                      # task registrations
uv run pre-commit run --all-files  # ruff, codespell, file checks
uv run isaaclab --editor           # Pylance / basedpyright configuration (add --extra isaacsim to find Isaac Sim)
```

Tuning knobs:

- **`tasks/tactile_inhand/layout.py`:** grasp, squeeze, presentation turns, feel directions, objects.
- **`tactile/hand22.py`:** sensing-point layout and noise of the fingertip model. Set it to your hand's layout by
  counting the `point_forces` in `ros2 topic echo /fingertip_tactile/index --once`.
- **`GPISConfig` / `MapConfig`:** length scale, noise, free-space weight, shape prior, motion tracking.
- **`ExplorerConfig`:** exploration strategy, touch budget, speeds, stopping rule.
- **`TactileNoise`:** sensor and kinematic noise for robustness studies.

## Limitations and roadmap

Limitations:

- **Simulation only so far.** Nothing has run on the physical robot yet.
- **The fingertip sensor model is a stand-in.** It is a configurable grid of sensing points with Gaussian contact
  spreading, not a calibrated model of Wuji's sensor. Wuji's sensing-point layout is defined by the device at run
  time and is not published.
- **The pick-up policy is a teacher.** It sees the exact object pose; a touch-only student policy is the next step.
- **In-hand exploration follows a fixed schedule** of 8 turns × 2 feels. Choosing the next turn by expected
  information gain, as the table-top task already does for touches, is open.
- **Shapes.** Recognition covers spheres, boxes and cylinders. Other shapes are captured only by the free-form
  implicit surface.
- **Slip handling is a safety net**, and the exploration runs slower than real time.

Roadmap:

- A ROS 2 bridge for the real hand: `FingertipTactile` messages into `hand22.decode_fingertip`, and joint states
  into forward kinematics.
- A touch-only student pick-up policy.
- Information-driven turn and feel selection.
- More objects, including surgical instruments.
- Instrument identification in the sorting task.

## Troubleshooting

<details>
<summary><b>In-hand exploration</b></summary>

| symptom | likely cause / where to look |
|---|---|
| the object drops at the start (the environment resets) | grip too weak: `layout.SQUEEZE`, `PAD_TOUCH_FORCE`; contact offsets of the pad colliders |
| "the object is not held at the start" | `layout.GRASP_POSTURE` / `IN_HAND_POSE` do not match the pads of your asset version |
| feels report "0 of 5 fingertips touched" | the left arm cannot reach: try other `layout.FEEL_POSES` |
| weight far from the true mass | sign convention of the contact sensor's friction forces; holding contacts on links other than the pads |
| frequent "possible slip" | slower turns (`skill._choreography`, 1.6 s per turn), a larger `SQUEEZE` |
| the live window does not open | `uv pip install rerun-sdk` in the Isaac Lab environment, or `--live matplotlib` |

</details>

<details>
<summary><b>Table-top mapping</b></summary>

| symptom | likely cause / where to look |
|---|---|
| an arm does not move, or oscillates | `mdp/fingertip_ik.py` gains (`damping`, `posture_gain`, `max_joint_step`); targets out of reach show as `unreachable` probes |
| arms move but `touched-unmapped` / no contacts | `activate_contact_sensors=True` on the robot spawn, sensor prim paths in `mdp/tactile.py`, `TOUCH_THRESHOLD` in `skill.py` |
| many `miss` outcomes | objects outside the search patch (`CUBE_REGION`, `BALL_REGION`, `SEARCH_HALF` in `layout.py`) |
| the ball rolls away (Free task) | `angular_damping` of the ball in `env_cfg.py`; a slower `probe_speed` in `ExplorerConfig` |

</details>

<details>
<summary><b>Environment and editor</b></summary>

- **Pylance or basedpyright cannot resolve modules.** Select the interpreter that ran `isaaclab --editor`, then reload
  the window. Edit `extraPaths` in `pyrightconfig.json` to add or drop extension folders.
- **The project's `uv sync` cannot find Isaac Lab.** Fix the paths in `[tool.uv.sources]` of `pyproject.toml`.
- **Physics presets.** `uv run isaaclab list_envs --show_presets` lists them; select one with `physics=<preset>`.

</details>

## References

The methods combined here come from this research line:

- S. J. Lederman, R. L. Klatzky. *Hand movements: A window into haptic object recognition.* Cognitive Psychology, 1987.
- O. Williams, A. Fitzgibbon. *Gaussian process implicit surfaces.* Gaussian Processes in Practice workshop, 2006.
- S. Dragiev, M. Toussaint, M. Gienger. *Gaussian process implicit surfaces for shape estimation and grasping.* ICRA 2011.
- A. Petrovskaya, O. Khatib. *Global localization of objects via touch.* IEEE Transactions on Robotics, 2011.
- M. Björkman, Y. Bekiroglu, V. Högman, D. Kragic. *Enhancing visual perception of shape through tactile glances.* IROS 2013.
- Z. Yi et al. *Active tactile object exploration with Gaussian processes.* IROS 2016.
- D. Chen, B. Zhou, V. Koltun, P. Krähenbühl. *Learning by cheating.* CoRL 2019 (privileged teachers).
- S. Suresh et al. *Tactile SLAM: Real-time inference of shape and pose from planar pushing.* ICRA 2021.
- S. Suresh et al. *NeuralFeels with neural fields: Visuotactile perception for in-hand manipulation.* Science Robotics, 2024.

## Acknowledgements and asset licenses

- [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause) and Isaac Sim: simulation framework, task
  structure, and the lift and reach recipes the RL tasks start from.
- [OpenArm](https://github.com/enactic/openarm) by Enactic, and its [Isaac Lab configuration](https://github.com/enactic/openarm_isaac_lab).
- [Wuji Technology](https://github.com/wuji-technology): the Hand 2.2 drive parameters (wuji-isaaclab) and the tactile and
  IMU interfaces this project mirrors.
- [NVIDIA SimReady assets](https://huggingface.co/datasets/nvidia/simready-assets): artery forceps
  (`instrument_artery_forceps_b01`) and sterilizing container (`container_system_sterilising_e01`), CC-BY-4.0.
  Please credit NVIDIA when publishing results that use them.
- Isaac Sim prop `Props/Mounts/SeattleLabTable`.
- [Rerun](https://rerun.io) for the live view.

## License

BSD-3-Clause © 2026 Sethuram Gautham Rajakumar. See [LICENSE](LICENSE). Third-party assets keep their own licenses
(see above).
