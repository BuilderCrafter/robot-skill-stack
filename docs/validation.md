# Validation

Use the unchanged launchers and existing Isaac Sim installation. University target:
Isaac Sim 5.1.0-rc.19, Python 3.11, NumPy 1.26.4 and py_trees 2.6.0. Do not add
`--no-ros-env`, change SDK files or increase the camera/mapping budgets.

## Offline checks

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --unit-only
```

This runs the architecture and syntax checks, followed by unittest discovery
under `tests/unit/`. Plain Python 3.11/3.12 with `requirements.txt` supports these
SDK-free checks. The independent physical-reference tests also use SciPy when
available. Native acceptance uses the existing Isaac scientific environment. Production adds
no dependency. Tests requiring native SDK construction belong to native groups.

Coverage includes direct/backend delegation, skills and held state, BT/runtime
ownership, Franka solver initialization, global Lula registration, joint routes,
finite floor coverage and the enhanced collision model,
frozen RGB-D assembly and admission, source timestamps and FREE evidence,
reconstruction, self-filtering, occupancy/obstacle extraction, process-worker
immutability/isolation, observation lifecycle and GUI/bootstrap behavior.

## Native acceptance

Run a group through the existing launcher. Each scenario gets a fresh headless
Isaac process. The default runs the offline checks and all seven native cases
sequentially.

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --group perception --artifacts-dir outputs/perception
./run_isaac_python.sh scripts/run_all_regressions.py --group manipulation --artifacts-dir outputs/manipulation
./run_isaac_python.sh scripts/run_all_regressions.py --group spatial_mapping --artifacts-dir outputs/mapping
./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global
```

| Group | What the scenarios measure |
|---|---|
| `perception` | V1 cube geometry and identity after displacement. Two-camera multiview geometry, stable tracks and continuous fresh visibility at rest and during an arm approach. |
| `manipulation` | Two distinct perceived cubes, physical lifts, held Home, occupied-target refusal before commands, recovery, release, placement accuracy and final Home. |
| `spatial_mapping` | Fresh GT and RGB-D occupancy with multiview semantics, shared camera exposures, measured robot returns, filter failure and recovery, Stop/Play, reinitialization and shutdown. |
| `global` | GT and reconstructed RGB-D obstacle detours, plus open-workspace GT motion. All three use the independent physical veto. |

With `--artifacts-dir`, each invocation retains its own logs, result JSON and
summary in a new subdirectory. A native pass requires a clean child exit and a
passing result with measurements. Multiview can recover accurate geometry on a
publication and still fail when an object disappears between publications.
The [original multiview measurements](multiview-native-validation.md) record
that live limitation.

Global acceptance copies only frozen fixture data and the necessary independent
numeric/cooked-geometry reference helpers. It does not import research scripts.
Each selected plan uses normal production source capture and IK. Actual PhysX
cooked geometry, independent URDF FK, original route/spline sampling, query budgets
and numerical allowances can veto execution before any arm command. Physical
references are confined to the evaluator. Both detour cases require a meaningful
detour and an obstructed straight control between the same endpoints. The RGB-D
case also checks the camera timestamps and proxy budget, records the original
occupied boxes, then closes the source and verifies that the next request issues
no arm commands.

## Acceptance evidence

Inspect result JSON, not only process exit status or SDK startup. Require:
actual movement, target position/orientation results, sampled physics coverage,
contacts/proximity and saturation status, planner ownership/closure, source
identity/age/qualification, immutable publication and final shutdown. Capture
failures and safe refusals separately from successful motion. Stop/Play and
cancellation must invalidate late work and leave no stale controller ownership.
GUI unit tests use the real extension callbacks with a test UI; native runtime
construction exercises the same bootstrap. The final workstation GUI display
still needs its normal operator review.

The native reconstructed RGB-D detour registered 24 mapped boxes. The sampled
physical veto admitted the route and rejected its straight control. The arm
reached the goal within 1.29 mm with zero reported contacts over 137 observed
physics steps. Source age at selection was 0.601 s.

The first GT runs rejected both movements because voxelization of the authored
floor produced a duplicate cuboid reaching 10 mm above Z = 0. GT acquisition
for global planning now skips the exact prims `/World/GroundPlane/CollisionMesh`
and `/World/GroundPlane/CollisionPlane` before rasterization. Comparison with
the original publications showed that only this cuboid disappeared. Both detour
fixture boxes retained their centers, dimensions and orientations.

| GT native repeat | Mapped boxes | Endpoint error | Observed physics steps | Reported contacts |
|---|---:|---:|---:|---:|
| Obstacle detour | 2 | 0.88 mm | 109 | 0 |
| Open workspace | 0 | 1.01 mm | 87 | 0 |

Both movements passed fixed-base preflight against the Lula floor, passed the
independent physical veto and reached the goal. The evaluator identified the
actual USD collision plane as the closest surface to the mounted base in both
runs. For the detour it rejected the straight control at the fixture post.

Sampled clearance and contact counts describe only the observed run. RGB-D
freshness and reconstruction limits still apply. See [integration results](integration-rgbd-global-rrt.md).

The retired multiview A/B and replay scripts, control diagnostics and benchmark
drivers are available at [the pre-cleanup revision](https://github.com/BuilderCrafter/robot-skill-stack/tree/85af2ec686fdad73e6dc3492c0c0f3781c7d0fea).
Historical replays also need the original captures recorded in the
[fixed-input study](multiview-performance-ab.md).
