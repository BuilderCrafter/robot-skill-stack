# Validation

Run commands from the repository root. The [regression runner](../scripts/run_all_regressions.py)
starts each native scenario in a fresh headless Isaac process, one at a time. With no group
selection it runs the architecture check, unit discovery and all seven native cases. See
[workstation setup](../README.md) for the launcher and dependencies.

## Commands

```bash
# Architecture boundaries and Python syntax only
python3 scripts/check_architecture.py

# Architecture, syntax and the complete SDK-free unit suite
./run_isaac_python.sh scripts/run_all_regressions.py --unit-only

# Native groups, with logs and measured results retained
./run_isaac_python.sh scripts/run_all_regressions.py --group perception --artifacts-dir outputs/perception
./run_isaac_python.sh scripts/run_all_regressions.py --group manipulation --artifacts-dir outputs/manipulation
./run_isaac_python.sh scripts/run_all_regressions.py --group spatial_mapping --artifacts-dir outputs/mapping
./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global
```

The unit group can also run under host Python 3.11 or 3.12 with the
[pinned dependencies](../requirements.txt). Install SciPy in the host environment to exercise the
independent physical-reference tests that require it. Each retained run writes a fresh subdirectory
under its artifacts directory. The runner requires a successful child exit and a passing native JSON
result with measurements. Check the group exit status and `summary.json` even when Kit exits
normally.

## Final integrated run, 5 December 2026

Tested commit `cb20c19a634f2b6c324f2b6c324f2f3e1683b99024fcfaf6` on
`refactor/thesis-cleanup`. The complete runner returned **FAIL** (exit 1).
Architecture and syntax passed, all 316 SDK-free tests passed in 15.850 s, and six of seven
native cases passed. Live multiview failed its continuous freshness and visibility criteria.

The run used a clean Git export, the existing Isaac Sim 5.1.0-rc.19 container, Python 3.11.13,
repository-local NumPy 1.26.4 and py_trees 2.6.0, and SciPy 1.15.3. The headless Ubuntu 24.04.2 VM had
a 2.20 GHz Intel Xeon (6 cores / 12 logical CPUs), 47 GiB of RAM and an NVIDIA L4 with
23,034 MiB of GPU memory (driver 580.178.04). OpenBLAS, OMP and MKL each used a one-thread environment setting.
The seven native cases ran sequentially, once each, using their existing acceptance criteria.

```bash
./run_isaac_python.sh scripts/run_all_regressions.py --group all --artifacts-dir outputs/final-cleanup-validation
```

| Native case | Result | Measurements |
|---|---|---|
| V1 playground | **PASS** | One cube, `object_1`, had 1.44 mm center error and 1.85 mm dimension error. Six successive fresh publications retained its ID. Moving the cube gave 1.71 mm center error under the same ID. This scenario moves the cube only. |
| Multiview perception | **FAIL** | Both cameras supported Square and Rectangle (boxes) and SmallSphere and LargeSphere (spheres). Maximum center and dimension errors were 0.286 and 0.542 mm. All six accepted static publications retained the four IDs and valid geometry. Age reached 1.222 s. The large sphere was missing on 84/597 arm-motion samples. |
| Two-cube manipulation | **PASS** | `object_2` and `object_1` lifted 92.34 and 91.85 mm and moved 290.02 and 306.99 mm during held Home. Occupied Place returned `target_occupied` with zero commands and preserved the held ID. Both cubes completed valid Place and final Home. Placement errors were 18.09 and 10.94 mm against a 25 mm limit. |
| Spatial mapping and lifecycle | **PASS** | GT published 28,296 occupied voxels and RGB-D published 512. The two shared exposures were 0.400 s old at evaluation. The filter masked 25 main-camera and 8 side-camera pixels. All 33 robot-only voxels were absent from the published map. Injected filter failure left semantics running, mapping recovered, Stop invalidated publication, and Play admitted new exposures in generation 2. Reinitialization and shutdown released both cameras. PhysX logged invalidated-view errors during the transition. |
| GT obstacle detour | **PASS** | Two occupied cuboids, 0.232 s old. The three-waypoint route reached a maximum deviation of 1.010 rad from the straight joint path. The independent physical check accepted the route and vetoed the straight control. Endpoint error was 0.882 mm. |
| Reconstructed RGB-D detour | **PASS** | The publication selected 64 occupied cuboids. Two qualified camera boxes and 22 remaining cuboids gave 24 planner obstacles. The original acquisition was 0.890 s old at admission (1.0 s limit). Maximum deviation of the three-waypoint route from the vetoed straight control was 1.289 rad. Endpoint error was 1.289 mm. Closing the source refused a subsequent request with zero arm commands. |
| GT open workspace | **PASS** | The 0.696 s old GT publication contained zero mapped boxes. The two-waypoint route passed the independent physical check and reached the target within 1.006 mm. The fixed floor remained active. |

All three global cases passed fixed-base preflight and closed the planner, strategy and runtime.
The independent evaluator checked 506, 624 and 379 route/trajectory samples for GT detour, RGB-D
detour and GT open respectively. Contact monitoring covered 109, 136 and 87 consecutive physics
steps with zero reported contacts and no saturated buffers. Independent forward kinematics, cooked
robot geometry and physical colliders including the floor supplied the veto. GT was confined to
evaluation in the RGB-D case. Sampled clearance and contact coverage do not establish continuous
collision safety. [Global harness](../tests/isaac/test_global_planning.py) ·
[Physical evaluator](../tests/support/global_physical.py)

### Perception freshness

The multiview run recorded 206 stale Kit samples, including gaps with a stationary arm. Twelve
samples in the three-second static window had no visible objects. The 12-simulation-second window
had 37 publications, zero rejected completions and zero worker errors. The approach, pre-grasp,
retreat and home legs missed the original large-sphere ID on 25/198, 21/131, 25/133 and 13/135
samples respectively. Visible motion samples had zero invalid sphere geometries and zero extra
tracks. Kit exited normally, but the result JSON preserved the failed assertion.

After warm-up, a separate diagnostic sampled each stationary scene on every Kit update for eight
seconds of wall time. Both profiles requested 5 Hz. The V1 acceptance case does not record a maximum age.
In the V1 diagnostic, 29 publications arrived from 40 synchronized captures. The cube was visible
and fresh on all 428 samples, with a maximum age of 0.742 s.

In multiview all 40 camera batches synchronized and reached the worker, which replaced 22 pending
jobs and delivered 17 results. All 17 published (2.12 Hz). Median worker service including transport
was 462 ms, pending wait was 107 ms and Kit delivery after completion took 15 ms. At publication
the original exposure was already 633 ms old at the median. The median interval to the next
publication was 453 ms, long enough to cross the one-second freshness limit. Of 332 Kit samples,
291 were fresh and visible, 36 stale and hidden, and five stale with visibility still set between
updates. Maximum sampled age was 1.136 s. The measured bottleneck was worker throughput. Camera
admission, lost completions and changes in classification do not explain the gaps in this window.

At the previous checkpoint the same visibility check reached 1.167 s and missed 58/586 motion
samples. Earlier native profiling measured about 2 publications/s and 491 ms median worker compute
at a requested 5 Hz. A controlled replay of the pre-cleanup main revision also needed 410 ms
median for one static batch against a 200 ms acquisition period. These measurements support a
workstation throughput limitation. The final run exposed no new cleanup regression. Continuous
visibility under arm motion, full multiview manipulation and GUI operation remain open for the
university workstation. [Historical reports and controlled comparisons](history.md)

The local VM retains the suite JSON, individual logs, profiles, traces and matched RGB-D input under
`outputs/final-cleanup-validation/run-6p6db9a0/`. The diagnostic script, JSON and logs are under
`outputs/final-cleanup-validation/cadence-Y6cMmB/`. The earlier consolidation receipts remain in
`outputs/native-phase2-WHutHg/`.
