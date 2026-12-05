# Robot Skill Stack

A modular Isaac Sim stack for the Franka Panda: asynchronous manipulation skills,
Behavior Trees, RGB-D perception, cached semantic observations, spatial occupancy
mapping and optional Lula RRT global planning.

MoveToPose, Home, Pick and Place retain the direct RMPflow manipulation baseline.
Global RRT plans against one spatial-mapping publication from ground truth or
RGB-D. RGB-D also supports experimental measured-box reconstruction.

## Quick start

Use the existing university workstation installation: **Isaac Sim 5.1.0-rc.19,
Python 3.11, NumPy 1.26.4 and py_trees 2.6.0**. From the repository root:

```bash
./run_isaac_sim.sh
```

Set `ISAAC_SIM` if the installation differs from `/home/etfrobotics/isaacsim`.
Open `scenes/playground.usd`, select `config/scenes/playground.toml` in the
**Robot Skill Stack** panel and press **Initialize Runtime**. Existing launchers,
repo-local `.deps`, USD scenes and default direct configuration are preserved.
Restart Isaac before switching setups. Do not introduce `--no-ros-env`.

The multi-view demonstration uses `scenes/multiview_perception_final.usda` and
`config/scenes/multiview_perception_final.toml`, with the original two 640×480
cameras. See [configuration](docs/configuration.md) for explicit source selection.
The [multiview guide](docs/multiview_rgbd.md) describes the pipeline and limitations;
the [demo setup](docs/multiview_perception_final.md) gives the matching scene.

## Motion options

Direct RMPflow remains the default and the complete Pick/Place baseline.
Global RRT uses the project Franka collision model and requires each finger to
remain within 1–5 mm. For ground-truth planning, enable the mapping worker.

```toml
[motion]
strategy = "global"

[spatial_mapping]
enabled = true
source = "ground_truth"
```

For the reconstructed RGB-D demo, use the same motion settings with this mapping
selection and the camera and workspace settings in the [nominal profile](tests/fixtures/global_rgbd_partial.toml).

```toml
[spatial_mapping]
enabled = true
source = "rgbd"
automatic_robot_filter = true
obstacle_representation = "reconstructed"
max_obstacles = 64
```

Both sources use bounded workspace occupancy. Reconstruction preserves selected
occupied cells, observed floor boxes and the 64-box budget.
Global motion retains intended-contact/carrying restrictions; use direct for
ordinary manipulation. See [global planning](docs/motion_planning.md) for limits.

## Validation

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --unit-only
./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global
./run_isaac_python.sh scripts/run_all_regressions.py --group spatial_mapping --artifacts-dir outputs/mapping
```

Native cases run sequentially and write fresh results. The global group covers
GT and nominal reconstructed RGB-D, with an independent cooked-geometry veto
before selected execution. Inspect actual motion, endpoint errors, contacts,
source identity and cleanup; process startup alone is not a passing scenario.
See [validation](docs/validation.md) and the [integration report](docs/integration-rgbd-global-rrt.md).

## Architecture and documentation

```text
GUI / Behavior Trees → RobotRuntime → skills → ManipulationBackend → MotionStrategy
RGB-D / GT → bounded observations → WorldModel → skills / GUI
RGB-D / GT → independent Spatial Mapping → immutable frozen planning source
```

Generic modules contain no Isaac imports. Bootstrap owns SDK construction,
cameras, workers and lifecycle; motion strategies own planner/controller cleanup.
The optional reactive obstacle-avoidance strategy is retired and rejected by
configuration. Ordinary direct RMPflow and manipulation recovery remain available.

- [Architecture](docs/architecture.md), [configuration](docs/configuration.md), [GUI](docs/gui.md).
- [Manipulation](docs/manipulation.md), [perception](docs/perception.md), [spatial mapping](docs/spatial_mapping.md).
- [Motion planning](docs/motion_planning.md), [validation](docs/validation.md), [control diagnostics](docs/control_diagnostic.md).
- Multiview research: [native runtime measurements](docs/multiview-native-validation.md)
  and [fixed-input geometry/performance experiments](docs/multiview-performance-ab.md).

Home is a captured startup TCP reference, not a certified safe configuration.
Finger positions do not prove object identity or prevent slipping. Sampled
clearance/contact evidence does not certify continuous swept collision safety.
Historical experiment tooling and reports remain on the preserved
[`feature/rgbd-rrt-autonomous`](https://github.com/BuilderCrafter/robot-skill-stack/tree/feature/rgbd-rrt-autonomous) branch.
