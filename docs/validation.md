# Validation

Use the unchanged launchers and existing Isaac Sim installation. University target:
Isaac Sim 5.1.0-rc.19, Python 3.11, NumPy 1.26.4 and py_trees 2.6.0. Do not add
`--no-ros-env`, change SDK files or increase the camera/mapping budgets.

## Offline checks

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --unit-only
```

This runs architecture/syntax checking, discovered production unit tests and eight
standalone ordinary manipulation/perception/runtime checks. Plain Python 3.11/3.12
with `requirements.txt` is also supported for these SDK-free checks. Independent
physical-reference unit tests additionally use SciPy when available; the native
acceptance path uses the existing Isaac scientific environment. Production adds
no dependency. Tests requiring native SDK construction belong to native groups.

Coverage includes direct/backend delegation, skills and held state, BT/runtime
ownership, Franka solver initialization, global Lula registration, joint routes,
finite floor coverage and the enhanced collision model,
frozen RGB-D assembly and admission, source timestamps and FREE evidence,
reconstruction, self-filtering, occupancy/obstacle extraction, process-worker
immutability/isolation, observation lifecycle and GUI/bootstrap behavior.

For a local multiview qualification change, choose focused checks instead of
automatically running the full suite:

```bash
python -m unittest tests.unit.test_multiview_provider \
  tests.unit.test_multiview_observability tests.unit.test_multiview_segmentation_readiness
python tests/multiview/occluded_box_replay.py \
  --data outputs/multiview-performance-ab-20261122/input.json \
  --result outputs/NEW-replay/world-model.json
```

The replay requires the original local native captures and manifest. It preserves
their timestamps and exercises association in a historical clock domain; it does
not validate live freshness. [Fixed-input experiments](multiview-performance-ab.md)
describe dataset hashes, analytic negative controls and controlled A/B reproduction.

## Bounded native checks

Run one Isaac process at a time and use fresh output directories:

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global
./run_isaac_python.sh scripts/run_all_regressions.py --group spatial_mapping --artifacts-dir outputs/mapping
./run_isaac_python.sh scripts/run_all_regressions.py --group isaac --artifacts-dir outputs/isaac
./run_isaac_python.sh scripts/run_all_regressions.py --group regression --artifacts-dir outputs/manipulation
```

| Group | Retained coverage |
|---|---|
| `global` | GT and reconstructed RGB-D detours through the same physical fixtures, plus an open-workspace GT movement. All use the independent physical veto |
| `spatial_mapping` | Normal asynchronous runtime, source matrix, Stop/Play, failure/recovery, reinitialization and shutdown |
| `isaac` | Perception discovery/manipulation and explicit direct Pick/Home/Place/cancellation |
| `regression` | Ordinary manipulation benchmark, grasp planning, reactive object-motion Pick rechecks, recovery, multi-object and placement feasibility |
| `multiview` | Camera source contract with the retained multi-view fixture |

The `test_reactive_pick.py` name refers to object-motion rechecks in ordinary
manipulation. It does not select the retired reactive obstacle-avoidance strategy.
Default `all` runs the retained groups sequentially; integration verification
uses the bounded cases above, not historical experiment matrices.

Individual headless acceptance commands:

```bash
./run_isaac_python.sh tests/multiview/test_final_native.py --headless \
  --result outputs/NEW-native-final/result.json --artifacts-dir outputs/NEW-native-final
./run_isaac_python.sh tests/isaac/test_motion_strategy.py --headless \
  --result outputs/NEW-direct/result.json --artifacts-dir outputs/NEW-direct
./run_isaac_python.sh tests/isaac/test_global_planning.py --source ground_truth \
  --result outputs/NEW-gt/result.json --artifacts-dir outputs/NEW-gt
./run_isaac_python.sh tests/isaac/test_global_planning.py --source rgbd \
  --result outputs/NEW-rgbd/result.json --artifacts-dir outputs/NEW-rgbd
./run_isaac_python.sh tests/isaac/test_global_planning.py --source ground_truth --open-workspace \
  --result outputs/NEW-open/result.json --artifacts-dir outputs/NEW-open
./run_isaac_python.sh tests/spatial_mapping/test_runtime_integration.py --headless --lifecycle-only \
  --result outputs/NEW-lifecycle/result.json --artifacts-dir outputs/NEW-lifecycle
```

The final-scene multiview check uses native cameras, the production asynchronous
runtime, a planner-selected pre-grasp approach and bounded lifecycle controls.
Read its [measured results](multiview-native-validation.md): geometry and lifecycle
pass, while stale visibility intervals remain a demo blocker.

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

Historical benchmark drivers, research-only tests and large experimental reports
are excluded from this integration. The preserved development branch retains that
history and its original evidence.
