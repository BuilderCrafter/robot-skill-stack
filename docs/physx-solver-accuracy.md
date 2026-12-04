# Permanent Franka solver accuracy in Isaac Sim

**GO for adoption review on the supported TGS demo.** Across 34 fresh Isaac processes, permanent 255 preserved loaded throughput, completed every cube manipulation and physically accepted detour that succeeded under the current scope, and reduced post-Home drift from 20.93 to 0.67 mm. The measurable cost was contact manipulation time. The ground-truth cube sequence took 10.0% longer, including 12.5% longer for Place. That trade-off favors eliminating the per-motion solver lease. The university workstation should repeat the loaded, cube and moving-Home comparisons before changing its demo default.

## Setup

The measured production commit was `0ba33e230d6a0d8efc140fa8e4e9260c9987ff2a` on `refactor/thesis-cleanup`. Brev provided an Intel Xeon at 2.20 GHz (6 cores, 12 logical CPUs), 47 GiB of RAM and an NVIDIA L4 (23,034 MiB, driver 580.178.04). Each run used the existing headless Isaac Sim 5.1.0-rc.19 container, Python 3.11.13, NumPy 1.26.4, repository launcher and dependencies. BLAS, OMP and MKL thread limits were one. The first Kit startup took 24.24 s. The remaining 33 took a median 14.25 s [14.04–14.82]. Workload timing began after startup.

| Franka readback, position / velocity iterations | A, current scope | B, session-long 255 |
|---|---:|---:|
| Asset as opened, every fresh process | 32 / 1 | 32 / 1 |
| After bootstrap, USD and native articulation | 32 / 1 | 255 / 1 |
| First two arm commands of every accepted global move | 255 / 1 | 255 / 1 |
| On completion, through the hold and at workload end | 32 / 1 | 255 / 1 |
| Production scope reported a solver change during moving execution | Yes | No |

B set the position attribute on `/Franka` in the anonymous USD session layer before runtime construction and reset. The scene used CPU TGS, 1/60 s physics and render steps, position iteration limits 1–255 and velocity limits 0–255. USD and Dynamic Control exposed the requested articulation counts. Effective solver-island iterations were unobservable through these interfaces. All 124 tracked production, configuration, scene and launcher files checked byte-for-byte against the checkout after the runs.

Both conditions used identical authored poses, geometry, materials, controller settings, forces, camera and planning profiles. Every pair had matching profile and articulation DOF-property hashes. During startup B's position setting already acted on the robot. The measured starting joints differed by up to 0.00264 rad, and the backend's measured Home targets differed by 1.21 mm and 0.00196 rad. Initial physical cube centers differed by less than 0.5 µm.

V4.1 recorded a 0.401 rad Home tracking abort at 32 iterations. At 255 the matched path passed, but restoring 32 before the arm had settled produced about 75 mm of subsequent TCP error. Both conditions here kept the resulting completion criterion of at most 0.01 rad/s continuously for 0.25 simulation seconds. [Historical stabilization experiment](https://github.com/BuilderCrafter/robot-skill-stack/blob/5ce1b7053d2fd94cd1ed62b93384d3979abed33c/docs/motion_planning_v4_1_stabilization.md)

The five repeated workloads each ran in the order A1, B1, B2, A2, A3, B3. Integrated cube and RGB-D detour each ran one A/B pair. Tables give the median and [minimum–maximum] when the range is visible at the displayed precision. P50 and P95 were computed within runs first. Δ is B minus A. Δ% is `100 × (median B / median A − 1)` before rounding. For percentages, absolute differences are percentage points. A dash means A was zero. Higher throughput means more work per wall second. Longer durations mean more waiting.

## Idle physics

The four-object thesis scene ran with camera and mapping processing disabled and the GT updater stopped. Each run warmed up for 4 wall seconds, then sampled 10. Physics steps and simulated time came from the world counters. Kit intervals came from the owner-thread monotonic clock. CPU uses 100% per logical CPU, RSS is Kit's end-window resident memory, and GPU busy time was sampled at 1 Hz.

| Metric | A, current | B, permanent 255 | Δ | Δ% |
|---|---:|---:|---:|---:|
| Physics steps and Kit updates/s | 161.93 [160.85–162.22] | 162.01 [160.84–162.36] | +0.07 | +0.05% |
| Simulation s/wall s | 2.699 [2.681–2.704] | 2.700 [2.681–2.706] | +0.001 | +0.05% |
| Kit interval P50, ms | 6.06 [6.05–6.09] | 6.05 [6.03–6.09] | -0.01 | -0.2% |
| Kit interval P95, ms | 6.84 [6.83–6.90] | 6.85 [6.83–6.91] | +0.01 | +0.1% |
| Kit CPU, % of one core | 353.8 [353.4–354.4] | 354.4 [353.6–355.2] | +0.6 | +0.2% |
| Kit RSS, MiB | 4544 [4523–4564] | 4567 [4557–4580] | +22 | +0.5% |
| GPU busy, % | 90.4 [86.2–91.9] | 91.9 [87.4–92.3] | +1.5 | +1.7% |
| Unrendered physics steps/s | 1287.3 [1287.1–1301.0] | 1286.1 [1283.6–1296.2] | -1.2 | -0.09% |
| Unrendered simulation s/wall s | 21.455 [21.452–21.683] | 21.435 [21.394–21.604] | -0.020 | -0.09% |
| Unrendered step P50, ms | 0.774 [0.764–0.774] | 0.774 [0.766–0.777] | +0.00035 | +0.04% |
| Unrendered step P95, ms | 0.847 [0.837–0.849] | 0.845 [0.844–0.847] | -0.002 | -0.2% |

The unrendered control used the stationary open scene after Home. Arm velocity was zero at entry. Each process warmed up for 240 physics steps, then took three blocks of 2,400 `world.step(render=False)` calls. Removing rendering exposed a 0.09% difference in stationary throughput.

## Perception and spatial mapping

The same four-object scene used two 640 × 480 cameras, a 5 Hz semantic target, 2 Hz mapping, 1,024 shared mapping rays, 10 mm voxels and the existing 1 s source limit. Each run warmed up for 12 wall seconds and sampled 18. Processing time includes worker computation and IPC. Source age runs from original camera acquisition to the first Kit update observing a publication. The harness counted distinct acquired frame tokens per camera and polled source health and visible objects approximately every 0.2 s.

| Metric | A, current | B, permanent 255 | Δ | Δ% |
|---|---:|---:|---:|---:|
| Physics steps and Kit updates/s | 36.59 [36.59–36.85] | 36.64 [36.04–36.82] | +0.05 | +0.1% |
| Simulation s/wall s | 0.610 [0.610–0.614] | 0.611 [0.601–0.614] | +0.001 | +0.1% |
| Kit interval P50, ms | 22.85 [22.46–22.95] | 23.18 [22.96–23.26] | +0.33 | +1.4% |
| Kit interval P95, ms | 52.44 [50.86–52.58] | 52.20 [51.79–53.73] | -0.23 | -0.4% |
| Kit and workers CPU, % of one core | 588.0 [588.0–588.5] | 587.6 [585.4–590.3] | -0.5 | -0.08% |
| Kit RSS, MiB | 4849 [4822–4889] | 4858 [4845–4860] | +10 | +0.2% |
| GPU busy, % | 48.5 [46.1–48.8] | 47.9 [47.1–50.6] | -0.6 | -1.3% |
| Distinct acquired frames/s per camera | 4.997 [4.995–5.045] | 4.998 [4.996–4.998] | +0.001 | +0.02% |

| Metric | A, current | B, permanent 255 | Δ | Δ% |
|---|---:|---:|---:|---:|
| Semantic publications/s | 2.164 [2.162–2.165] | 2.166 [2.165–2.166] | +0.001 | +0.06% |
| Semantic processing P50, ms | 458.2 [458.0–461.9] | 460.6 [457.2–463.3] | +2.4 | +0.5% |
| Semantic processing P95, ms | 478.7 [478.6–482.9] | 482.4 [481.3–484.6] | +3.6 | +0.8% |
| Semantic source age P50, ms | 591.7 [582.9–632.3] | 610.3 [597.8–633.3] | +18.6 | +3.1% |
| Semantic source age P95, ms | 697.2 [696.0–713.2] | 698.4 [697.7–701.8] | +1.2 | +0.2% |
| Mapping publications/s | 1.998 [1.996–1.999] | 1.999 [1.998–1.999] | +0.001 | +0.06% |
| Mapping processing P50, ms | 300.9 [294.9–301.1] | 305.6 [305.4–307.7] | +4.7 | +1.6% |
| Mapping processing P95, ms | 343.6 [341.3–346.8] | 351.9 [346.4–356.7] | +8.2 | +2.4% |
| Mapping source age P50, ms | 342.3 [342.1–342.4] | 354.2 [351.1–356.3] | +11.9 | +3.5% |
| Mapping source age P95, ms | 395.0 [383.4–395.3] | 406.0 [391.7–416.0] | +11.0 | +2.8% |
| Semantic source unfresh, % of polls | 8.3 [6.0–10.7] | 8.3 [3.6–14.1] | 0 | 0% |
| Fewer than four objects visible, % of polls | 8.3 [4.8–8.3] | 4.8 [3.6–9.4] | -3.6 | -42.9% |

Every 18 s window produced 39 semantic and 36 mapping publications. The semantic worker replaced a median 51 pending jobs in each condition (A 50–51, B 51–52, about 90 submissions per run). Neither worker recorded a failure or discarded result. Both sources had zero incomplete camera batches and rejected publications. Mapping had zero pending replacements and zero unfresh polls. Occasional loss of all four visible objects occurred under both settings. The run ranges overlap, and B's worst semantic unfresh fraction reached 14.1%. The data show a pre-existing semantic throughput limit and no consistent increase in disappearance.

## Direct RMPflow motion

Three matched playground runs per setting executed MoveToPose at (0.45, −0.25, 0.35) and (0.45, 0.25, 0.35) m, then Home. The cross-workspace move displaced a joint by 0.868 rad in A and 0.867 rad in B. All nine moves per setting passed the existing 25 mm and 0.10 rad tolerances with zero observed contacts. B's first endpoint was only 0.17 mm inside the position tolerance.

| Metric | A, current | B, permanent 255 | Δ | Δ% |
|---|---:|---:|---:|---:|
| Three moves, simulation s | 5.550 | 5.367 | -0.183 | -3.3% |
| Three moves, wall s | 3.936 [3.862–3.953] | 4.009 [3.978–4.092] | +0.073 | +1.8% |
| Physics steps and controller updates/s | 84.6 [84.2–86.2] | 80.3 [78.7–80.9] | -4.3 | -5.1% |
| First MoveToPose position error, mm | 23.81 | 24.83 | +1.02 | +4.3% |
| First MoveToPose orientation error, rad | 0.0103 | 0.0049 | -0.0054 | -52.1% |
| Cross-workspace position error, mm | 24.46 | 24.55 | +0.09 | +0.4% |
| Cross-workspace orientation error, rad | 0.0100 | 0.0035 | -0.0066 | -65.3% |
| Home position error, mm | 23.83 | 24.51 | +0.68 | +2.9% |
| Home orientation error, rad | 0.0107 | 0.0059 | -0.0048 | -44.8% |
| 1 s Home hold, peak TCP drift, mm | 2.918 | 0.984 | -1.934 | -66.3% |

The controller applied 333 updates across the three moves in A and 322 in B. Both direct Home holds reached zero measured speed. The largest joint travel beyond net displacement in the 1 s hold was 0.0000445 rad in A and 0.0000181 rad in B. These headless measurements show no sustained oscillation.

## Contact manipulation

The existing physical playground cube was picked, held for 1 simulation second, carried using direct Home, placed at (0.4465, 0.25, original cube height) m and observed for 2 more simulation seconds. GT localization isolated contact behavior in three pairs. A fourth, independent pair used multiview localization with mapping active. Each setting finished **3/3 GT and 1/1 perception-driven** Pick, held transfer and Place sequences. Gripper feedback was held after Pick and transfer, then free after Place. All runs preserved held identity and released the cube.

| Metric | A, current | B, permanent 255 | Δ | Δ% |
|---|---:|---:|---:|---:|
| Pick, wall s | 3.99 [3.95–4.01] | 4.34 [4.31–4.34] | +0.35 | +8.8% |
| Held Home transfer, wall s | 1.24 [1.22–1.25] | 1.28 [1.26–1.29] | +0.04 | +2.9% |
| Place, wall s | 4.29 [4.27–4.30] | 4.82 [4.78–4.87] | +0.53 | +12.5% |
| Three skills, simulation s | 12.533 | 12.733 | +0.200 | +1.6% |
| Three skills, wall s | 9.493 [9.481–9.548] | 10.446 [10.349–10.502] | +0.952 | +10.0% |
| Lift, mm | 92.71 | 92.41 | -0.30 | -0.3% |
| 1 s hold, cube displacement, mm | 1.163 | 0.589 | -0.574 | -49.3% |
| 1 s hold, slip relative to the gripper, mm | 0.017 | 0.011 | -0.006 | -36.1% |
| Transfer, slip relative to the gripper, mm | 0.979 | 0.782 | -0.197 | -20.2% |
| Settled placement error, mm | 21.61 | 14.58 | -7.03 | -32.5% |
| Perception-driven pair, three skills, wall s | 24.505 | 25.844 | +1.339 | +5.5% |
| Perception-driven pair, placement error, mm | 21.10 | 13.19 | -7.91 | -37.5% |

The settled cube showed zero observed translation or angular drift over the 2 s hold in both settings. Place had a free orientation, so a target angular error is undefined. Physical initial-to-placed rotation was 0.4301 rad in A and 0.3853 rad in B. During the GT sequence the fingers contacted the floor in both conditions (right 165 → 159 physics steps, left 98 → 98). The other observed pairs were hand or fingers against the cube. Contact-positive steps were 549/932 → 559/944, with uninterrupted sampling and zero saturation. The perception-driven pair lifted 92.20 → 92.08 mm. The two sphere props in the existing validation scene have visual geometry only. Their validated task is a pre-grasp approach, so physical sphere slip and placement remain unmeasured. [Sphere fixture](../scenes/multiview_perception_final.usda) · [Native validation](multiview-native-validation.md)

## Enhanced global RRT

Each pair used seed 123456, 10,000 maximum iterations, the enhanced collision model and the native direct move to the starting pose. The partial scene contained the same post and occluder. The arm interlock admitted each moving global trajectory only after the independent cooked-geometry sampler accepted it. For partial-scene detours, a straight joint interpolation also had to collide in that evaluation. Fixture transforms remained fixed and contact sampling covered every physics step of global execution. [Native acceptance](../tests/isaac/test_global_planning.py) · [Obstacle fixture](../tests/fixtures/global_partial.json)

| Request | A | B | Physical or source outcome |
|---|---:|---:|---|
| Static partial detour | 3/3 | 3/3 | All routes cleared the sampled veto. Every straight control predicted collision. |
| Home after static partial detour | 0/3 | 0/3 | `invalid_goal` at frozen-world collision validation, zero arm commands. |
| Already at goal in static partial scene | 3/3 | 3/3 | Stationary validation passed, zero arm commands. |
| Open-scene outward move, then moving Home | 3/3 | 3/3 | Both legs passed the independent veto. Subsequent already-at-goal probes issued zero commands and passed 3/3 each. |
| Fresh reconstructed RGB-D detour | 1/1 | 1/1 | Two inferred boxes and 24 camera proxies each. Both straight controls predicted collision. |
| Subsequent RGB-D Home and already-at-goal | 0/1 each | 0/1 each | Both requests refused reconstruction with `insufficient_observed_three_axis_patch` before an arm command. |

For the static detour the largest difference in measured start joints after direct setup was 0.01968 rad. All trajectories repeated exactly **within** their setting. Each used three waypoints with a maximum intermediate joint difference of 0.00575 rad across settings. Detour deviation was 1.0151 → 1.0101 rad, with 328 → 327 sampled trajectory points. Open Home used two waypoints and 192 → 191 points. No accepted global motion or subsequent hold recorded contact or sensor saturation.

Each RGB-D trial pinned a live publication to its original camera timestamps, aged 0.971 s in A and 0.541 s in B at source evaluation. The nominal obstacle world came from the publication. The independent physical veto used the scene colliders. The two measured starts differed by up to 0.02167 rad. With different live observations, the middle waypoint differed by up to 1.820 rad, and the sampled trajectories had 334 → 400 points. This single pair demonstrates a working detour under each setting. Its timing difference combines initial state, route choice and workload variation.

In the next two tables each cell shows A → B, followed by Δ (Δ%). Lula timing measures the planner call. The encompassing planning time includes independent validation and, for detours, the straight-path control.

| Metric | Static detour, 3 pairs | Open-scene Home, 3 pairs | RGB-D detour, 1 pair |
|---|---:|---:|---:|
| Lula planning and validation, ms | 281.4 [278.6–284.6] → 281.0 [274.3–295.1]<br>-0.4 (-0.1%) | 158.2 [153.9–183.7] → 161.1 [158.3–161.5]<br>+2.9 (+1.8%) | 439.8 → 496.8<br>+57.1 (+13.0%) |
| Planning including independent veto, wall s | 1.336 [1.317–1.434] → 1.333 [1.312–1.359]<br>-0.003 (-0.2%) | 0.428 [0.414–0.436] → 0.429 [0.428–0.455]<br>+0.001 (+0.3%) | 1.520 → 1.783<br>+0.264 (+17.3%) |
| Generated trajectory, simulation s | 1.251 → 1.246<br>-0.005 (-0.4%) | 0.730 → 0.725<br>-0.005 (-0.7%) | 1.275 → 1.527<br>+0.252 (+19.8%) |
| Execution, simulation s | 1.800 → 1.800<br>0 (0%) | 2.217 → 2.133<br>-0.083 (-3.8%) | 1.817 → 2.050<br>+0.233 (+12.8%) |
| Execution, wall s | 1.399 [1.383–1.419] → 1.403 [1.385–1.407]<br>+0.004 (+0.3%) | 1.704 [1.699–1.740] → 1.605 [1.605–1.623]<br>-0.099 (-5.8%) | 4.768 → 5.349<br>+0.582 (+12.2%) |
| Peak joint tracking error, rad | 0.03615 → 0.03612<br>-0.00003 (-0.07%) | 0.09063 → 0.08285<br>-0.00778 (-8.6%) | 0.03628 → 0.03573<br>-0.00055 (-1.5%) |
| Terminal position error, mm | 0.885 → 0.884<br>-0.002 (-0.2%) | 1.455 → 1.565<br>+0.111 (+7.6%) | 0.875 → 1.289<br>+0.414 (+47.4%) |
| Terminal orientation error, rad | 0.00161 → 0.00225<br>+0.00065 (+40.2%) | 0.00293 → 0.00268<br>-0.00025 (-8.6%) | 0.00242 → 0.00312<br>+0.00070 (+28.8%) |
| Terminal arm speed, rad/s | 0.00443 → 0.00443<br>+0.0000016 (+0.04%) | 0.00858 → 0.00811<br>-0.00047 (-5.5%) | 0.00444 → 0.00550<br>+0.00106 (+23.8%) |

## Five-second post-motion stability

After every accepted moving global request, the harness closed the arm-command interlock and observed 300 physics steps. TCP displacement is relative to the completion pose. Target error includes any offset already present at completion.

| Metric | Static detour, 3 pairs | Open-scene Home, 3 pairs | RGB-D detour, 1 pair |
|---|---:|---:|---:|
| Peak TCP displacement from completion, mm | 4.771 → 0.224<br>-4.547 (-95.3%) | 20.930 → 0.669<br>-20.261 (-96.8%) | 4.774 → 0.357<br>-4.417 (-92.5%) |
| Worst target position error, mm | 5.537 → 1.085<br>-4.453 (-80.4%) | 21.504 → 1.973<br>-19.531 (-90.8%) | 5.533 → 1.272<br>-4.262 (-77.0%) |
| Worst target orientation error, rad | 0.00996 → 0.00223<br>-0.00773 (-77.6%) | 0.03561 → 0.00321<br>-0.03240 (-91.0%) | 0.01069 → 0.00313<br>-0.00755 (-70.7%) |
| Peak arm joint speed, rad/s | 0.03793 → 0.00513<br>-0.03281 (-86.5%) | 0.10063 → 0.01038<br>-0.09025 (-89.7%) | 0.03787 → 0.00548<br>-0.03238 (-85.5%) |
| Final arm joint speed, rad/s | 0 → 0<br>0 (—) | 0 → 0<br>0 (—) | 0 → 0<br>0 (—) |

Moving Home showed the largest difference after scope release. Excess joint travel beyond net displacement fell from 0.01388 to 0.000026 rad. Home drift and cube placement error improved in every matched repetition. Brev's relative timings also depend on its CPU/GPU balance. On the workstation, the most informative checks are loaded throughput and mapping P95, the near-tolerance direct endpoint, the cube sequence cost and the Home hold. The single-pair RGB-D and integrated results carry no estimate of run-to-run variability.

## Reproduction and cleanup implications

Replay the historical comparison at `3803a7a9a8c67f38734b6c2bbf342c7ba29549dc`. That revision contains the scoped baseline and both experiment scripts. From the repository root, create a detached worktree and make the existing Isaac installation and repository dependencies available there. On Brev the dependency directory is `/workspace/robot-skill-stack/.deps` and the launcher uses `ISAAC_SIM=/isaac-sim`. [Historical harness](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/tests/isaac/solver_accuracy.py) · [Historical motion workloads](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/tests/isaac/solver_accuracy_motion.py)

The raw JSONL stores run order, workload, native counts, measured state, outcomes, trajectory hashes and source evidence. The CSV contains the paired statistics rounded to nine decimal places. The loop replays the recorded interleaving in a fresh output directory. A successful harness exit means the measurement completed. Each request's `ok` field records its skill result. [Raw measurements](assets/physx-solver-accuracy/measurements.jsonl) · [Paired metrics](assets/physx-solver-accuracy/paired.csv)

```bash
git worktree add --detach ../robot-skill-stack-solver-ab 3803a7a9a8c67f38734b6c2bbf342c7ba29549dc
cd ../robot-skill-stack-solver-ab
# Brev paths. Use the existing installation and dependency directory on another host.
ln -s /workspace/robot-skill-stack/.deps .deps
export ISAAC_SIM=/isaac-sim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r workload setting run; do
    extra=()
    if [[ $workload == open_home ]]; then extra=(--physics-control); fi
    ./run_isaac_python.sh tests/isaac/solver_accuracy.py "$workload" "$setting" \
        "outputs/solver-replay/$run.json" "${extra[@]}" </dev/null || break
done < <(python3 -c 'import json, sys
for line in sys.stdin:
    row = json.loads(line)
    print(row["workload"], row["setting"], row["run_id"])' \
    < docs/assets/physx-solver-accuracy/measurements.jsonl)
```

At the time of the study, adoption could replace the 140-line solver lease module and roughly 25–35 lines of executor acquisition, restoration and retry logic with Franka initialization and a startup check of solver type, scene ceiling and actor request. Most of the 11 tests in the 277-line lease test module and about three executor cases specific to lease activation or cleanup could retire. Other lifecycle tests still exercise grasp changes, cancellation and ownership. Their lease assertions could be removed while retaining the final hold, measured settling, measured-state and physical acceptance checks. [Historical solver lease](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/robot_skill_stack/integrations/isaac/manipulation/motion/global_solver.py) · [Historical executor](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/robot_skill_stack/integrations/isaac/manipulation/motion/global_rrt.py) · [Historical lease tests](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/tests/unit/test_global_solver_scope_v4_1.py)
