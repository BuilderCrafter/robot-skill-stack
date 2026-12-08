# Robot Skill Stack

Robot Skill Stack is a master's thesis robotics research prototype for the Franka Panda in Isaac
Sim. It studies how a simulated arm can identify tabletop objects, track them through a grasp and
place, and use measured obstacles to plan free-space motion.

## How the application works

| Subsystem | Role |
|---|---|
| Semantic perception | Ground truth, single-camera V1 RGB-D, or calibrated multiview perception publishes object observations. The persistent WorldModel tracks IDs, poses, geometry, visibility and held state for the skills and GUI. |
| Spatial mapping | Every runtime builds an occupancy grid from an independently selected ground-truth or RGB-D source. RGB-D robot self-filtering removes returns from the arm using link poses matched to each exposure. Occupied cells yield obstacle boxes for global planning. Experimental RGB-D reconstruction can also infer boxes when the observed surfaces support their bounds. |
| Manipulation | The GUI and behavior trees call the same asynchronous MoveToPose, Home, Pick and Place skills. Place checks the destination volume against one fresh occupancy map. It rejects known occupied cells and permits unknown space inside the map. The Franka backend uses direct RMPflow by default, including for Pick and Place. Optional global Lula RRT uses a frozen set of mapped obstacles for empty-gripper, free-space moves in a static scene. |

## Run on the university workstation

Use the existing Isaac Sim **5.1.0-rc.19** installation and its Python 3.11. Run commands from the
repository root. The launchers default to `/home/etfrobotics/isaacsim`. For another installation,
run `export ISAAC_SIM=/absolute/path/to/isaacsim` with its actual path. Install NumPy 1.26.4 and
py_trees 2.6.0 in the repository-local `.deps` directory once, then launch the GUI. [Dependency pins](requirements.txt)

```bash
./run_isaac_python.sh -m pip install --target .deps -r requirements.txt
./run_isaac_sim.sh
```

For later sessions, run `./run_isaac_sim.sh`. It puts `.deps` first on the Python path, imports
NumPy before Kit starts, and enables the Robot Skill Stack extension. Open a stage, select its
**Scene Profile** in the panel and press **Initialize Runtime**. To change profiles on the same
stage and robot, release any held object, press **Shutdown Runtime**, select or edit the TOML and
press **Initialize Runtime** again.

| Demonstration | Stage and **Scene Profile** | What to try |
|---|---|---|
| Playground | [Stage](scenes/playground.usd) · [Profile](config/scenes/playground.toml) | Select the visible cube, press **Pick**, then **Home**. Enter a free **Target XYZ** for the cube's center in world meters, press **Place**, then **Home**. |
| Multiview perception | [Stage](scenes/multiview_perception_final.usda) · [Profile](config/scenes/multiview_perception_final.toml) | Inspect the tracked IDs and measured shapes of two boxes and two spheres seen by the two cameras. |

On the `showcase` branch, four scene profiles can show cameras, semantic perception, spatial mapping, Place decisions and planned global tool paths alongside Isaac. [Install the viewers and select a demonstration](docs/showcase.md)

## Validation

Architecture, syntax and all **320 SDK-free tests passed** for occupancy-based placement. Native
mapping and all three global motions passed. An obstacle outside the semantic workspace blocked
Place before the robot moved. Repeated V1 manipulation on Brev can exceed the one-second semantic
freshness limit. Matched runs also crossed that limit with mapping disabled on the pre-feature
revision. Both placements passed with ground-truth object identities and RGB-D mapping. Repeated
native manipulation on the university workstation, live multiview validation and GUI polish remain
outstanding. [Measured results and limitations](docs/validation.md)

Run the SDK-free checks with host Python 3.11 or 3.12 and the pinned dependencies. Include SciPy for
the independent physical-reference tests. On the workstation, the same `--unit-only` command works
with `./run_isaac_python.sh` in place of `python3`.

```bash
python3 scripts/run_all_regressions.py --unit-only
```

Choose one native group, or use the last command to run the complete suite. Native cases run one
Isaac process at a time. Each command retains logs and results in a fresh output directory.

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --group perception --artifacts-dir outputs/perception
./run_isaac_python.sh scripts/run_all_regressions.py --group manipulation --artifacts-dir outputs/manipulation
./run_isaac_python.sh scripts/run_all_regressions.py --group spatial_mapping --artifacts-dir outputs/mapping
./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global
./run_isaac_python.sh scripts/run_all_regressions.py --group all --artifacts-dir outputs/validation
```

## Technical guides

- [Architecture and runtime ownership](docs/architecture.md) · [Scene configuration](docs/configuration.md) · [GUI controls](docs/gui.md)
- [Semantic perception](docs/perception.md) · [Spatial mapping](docs/spatial_mapping.md) · [Manipulation skills](docs/manipulation.md) · [Motion planning](docs/motion_planning.md)
- [Historical research reports and evidence](docs/history.md)
