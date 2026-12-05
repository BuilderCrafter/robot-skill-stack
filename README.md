# Robot Skill Stack

An Isaac Sim thesis prototype for the Franka Panda. It discovers tabletop objects from depth, tracks
them through manipulation, and executes MoveToPose, Home, Pick and Place as asynchronous skills or
behavior trees. The default motion controller is direct RMPflow. For empty-gripper motion in a
static scene, Lula RRT can plan a detour around obstacles supplied by spatial mapping.

## Run on the university workstation

Use the existing **Isaac Sim 5.1.0-rc.19** installation with its Python 3.11. Run commands from the
repository root. The launchers default to `/home/etfrobotics/isaacsim`. For another installation,
first set `export ISAAC_SIM=/absolute/path/to/isaacsim`.

A fresh checkout needs the pinned NumPy 1.26.4 and py_trees 2.6.0 in the repository-local `.deps`
directory. Install them once with the Isaac interpreter.

```bash
./run_isaac_python.sh -m pip install --target .deps -r requirements.txt
./run_isaac_sim.sh
```

With dependencies already installed, run just `./run_isaac_sim.sh`. The launcher puts `.deps` first,
imports NumPy before Kit starts, and opens the full GUI with the project extension enabled and ROS
bridge startup disabled.

1. Open [the playground scene](scenes/playground.usd) in Isaac. In **Robot Skill Stack → Scene
   Profile**, select [the playground profile](config/scenes/playground.toml) and press **Initialize
   Runtime**.
2. Wait for a visible cube, select its object ID and press **Pick**. Press **Home** to move while
   carrying it.
3. Enter a free **Target XYZ** in world meters for the **center of the cube**. Press **Place**, then
   **Home**.

For the two-camera perception demonstration, restart Isaac with
[the four-object scene](scenes/multiview_perception_final.usda) and
[its matching profile](config/scenes/multiview_perception_final.toml). The current native check
measures accurate geometry and still fails continuous visibility during arm motion.

## How the parts fit

| Path | Purpose |
|---|---|
| GUI or behavior tree → runtime → skill → Franka backend | Admits one command and executes it through the selected motion strategy. |
| Cameras or ground truth → semantic observations → WorldModel | Supplies persistent IDs, measured poses and primitive geometry to skills and the GUI. |
| Cameras or ground truth → spatial mapping → global planner | Supplies a frozen set of obstacle boxes. Camera-derived box reconstruction is experimental. |

## Validation and technical guides

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --unit-only
./run_isaac_python.sh scripts/run_all_regressions.py --group manipulation --artifacts-dir outputs/manipulation
```

- [Architecture and runtime ownership](docs/architecture.md) · [Scene configuration](docs/configuration.md) · [GUI controls](docs/gui.md)
- [Semantic perception](docs/perception.md) · [Spatial mapping](docs/spatial_mapping.md) · [Motion planning](docs/motion_planning.md) · [Manipulation skills](docs/manipulation.md)
- [Acceptance commands and measured status](docs/validation.md) · [Research reports and evidence](docs/history.md)
