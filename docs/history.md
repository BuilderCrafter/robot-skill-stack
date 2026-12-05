# Research history

Use [validation](validation.md) for the status of the cleaned implementation. The links below open
the reports and evidence at the revisions that recorded them. Names, configurations and test counts
in a report describe that checkpoint.

## Perception

| Research question | Finding and boundary | Archived evidence |
|---|---|---|
| Which camera arrangement supported the cube/sphere demonstration? | Keeping Camera A and adding the side view gave the strongest independent shortlist result (31/33 static classifications). Hidden geometry and clearance failures precluded a manipulation-readiness claim. | `cdd2be9` [Layout report](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/docs/multiview_perception_final.md) · [Calibration, figures and holdouts](https://github.com/BuilderCrafter/robot-skill-stack/tree/cdd2be9bfa6e95295c83b41d69819579b6dcde94/docs/assets/multiview_final) · [Observability study](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/docs/multiview_geometric_observability.md) · [Readiness study](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/docs/multiview_manipulation_readiness.md) · [Robustness controls](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/docs/multiview_robustness_performance.md) |
| Could native multiview maintain fresh tracks during an arm approach? | Four accurate and stable IDs on fresh static publications. Throughput was about 2 Hz at 5 Hz requested. In the complete motion session the target disappeared on 19/88 samples. The arm approached the sphere without attempting a grasp. | `7940ec4` [Native report, timing tables and capture inventory](https://github.com/BuilderCrafter/robot-skill-stack/blob/7940ec41a1a429dc84172bd20fa24e28443daaed/docs/multiview-native-validation.md) |
| Which segmentation and fitting changes preserved measured geometry? | A measured connected footprint recovered the occluded 487-point Square. Nearby rotated boxes remained unresolved. Replaying a frozen exposure tests geometry but cannot measure live availability. | `c0a7317` [Controlled A/B results and input hashes](https://github.com/BuilderCrafter/robot-skill-stack/blob/c0a731768c1eccacf7d5ea34e7363ca2a220a9be/docs/multiview-performance-ab.md) · [Native and negative fixture provenance](https://github.com/BuilderCrafter/robot-skill-stack/blob/c0a731768c1eccacf7d5ea34e7363ca2a220a9be/tests/fixtures/multiview_occluded_box.json) · [Frozen point clouds](https://github.com/BuilderCrafter/robot-skill-stack/blob/c0a731768c1eccacf7d5ea34e7363ca2a220a9be/tests/fixtures/multiview_occluded_box.npz) |
| Could the multiview algorithm run with one camera? | Across static, pre-grasp and home exposures, the main-only replay lost the occluded Square and the side-only replay left the Rectangle unknown. Both views together retained four graspable objects. This was an offline replay of three exposures. | `394f69b` [Per-view results, raw-result digest and replay method](https://github.com/BuilderCrafter/robot-skill-stack/blob/394f69bb69a8ddf1fe4e81dd6bb824764c1d348c/docs/multiview-single-camera.md) · [Replay driver](https://github.com/BuilderCrafter/robot-skill-stack/blob/394f69bb69a8ddf1fe4e81dd6bb824764c1d348c/tests/multiview/single_camera_replay.py) |

The large native image/depth buffers and detailed A/B timings are external to Git. The reports
identify the validation VM directories under `outputs/multiview-native-20261122/`,
`outputs/multiview-performance-ab-20261122/` and `outputs/multiview-single-camera-20261124/`, along
with the calibration or hashes needed to identify the inputs.

## Manipulation, mapping and planning

| Research question | Finding and boundary | Archived evidence |
|---|---|---|
| Why did an otherwise successful grasp trajectory wobble under contact? | Holding arm targets and using frame-derived velocity reduced drift. Four subsequent workstation Pick/Place trials met the 25 mm physical placement gate. Finger feedback and sampled motion cannot establish general collision avoidance. | [Workstation measurements and operator observations](https://github.com/BuilderCrafter/robot-skill-stack/blob/25e594353aa299094eb8c0cc3f76264629022fd4/docs/control_diagnostic.md) · `6f696d0` [Original repair chronology](https://github.com/BuilderCrafter/robot-skill-stack/blob/6f696d0d9dd19accf9bdfa3270bd7873427ca6aa/docs/phase_3a_regression_repairs.md) |
| How well did the stock and enhanced Franka spheres cover the moving bodies? | Adding 47 spheres to the stock 55 raised sampled surface coverage from 67.02% to 100% across ten cooked moving solids. The worst sampled finger gap fell from 39.575 mm to zero. Each measured finger and exposed target must stay within 1–5 mm. The fixed base has a separate guard. The enhanced model rejected all 30 recorded collision counterexamples and retained all 11 reachable cases. All 13 round trips reported zero contacts, but their identical two-waypoint paths left obstacle-induced detouring and continuous collision safety unproven. | [Stock/enhanced coverage, finger envelope and native trials](https://github.com/BuilderCrafter/robot-skill-stack/blob/83a1197da593286d7057977ecd5ed711111b37cf/docs/motion_planning_v4_2_collision_model.md) |
| Could archived RGB-D exposures constrain hidden obstacle bounds? | Qualified boxes enclosed both physical references in the static and v43 captures. All ten negative controls withheld geometry. These offline results did not resolve floor/base rejection or source freshness for native planning. | `cdd2be9` [Visibility-aware geometry results](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/reports/finalization/rgbd-visibility-final.md) · [Native admission and hardening experiments](https://github.com/BuilderCrafter/robot-skill-stack/blob/cdd2be9bfa6e95295c83b41d69819579b6dcde94/reports/finalization/rgbd-final-hardening.md) |
| Could an ordinary request plan and execute a reconstructed detour? | The integrated nominal partial scene reached the goal within 0.875 mm, with 24 mapped proxies and an independently vetoed straight control. Source age was 962.149 ms against a one-second limit. Earlier failures and the limited freshness margin are part of the record. | `5b61d44` [Integration report](https://github.com/BuilderCrafter/robot-skill-stack/blob/5b61d4442d74e3afd76420ffc11e8e3ab0b21937/docs/integration-rgbd-global-rrt.md) · [Validation receipt](https://github.com/BuilderCrafter/robot-skill-stack/blob/5b61d4442d74e3afd76420ffc11e8e3ab0b21937/docs/assets/integration-rgbd-global-rrt/validation.json) · [External raw-file manifest](https://github.com/BuilderCrafter/robot-skill-stack/blob/5b61d4442d74e3afd76420ffc11e8e3ab0b21937/docs/assets/integration-rgbd-global-rrt/raw-manifest.json) |
| Should the Franka keep elevated TGS position accuracy throughout the session? | Across 34 native processes, post-Home drift fell from 20.93 to 0.67 mm. Loaded throughput was similar, while the GT cube sequence took 10% longer. These measurements describe the tested TGS setup. | `3803a7a` [Solver comparison](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/docs/physx-solver-accuracy.md) · [Run measurements](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/docs/assets/physx-solver-accuracy/measurements.jsonl) · [Paired statistics](https://github.com/BuilderCrafter/robot-skill-stack/blob/3803a7a9a8c67f38734b6c2bbf342c7ba29549dc/docs/assets/physx-solver-accuracy/paired.csv) |
| Why did GT planning refuse the mounted base? | Rasterizing the authored floor duplicated Lula's floor and produced a box reaching 10 mm above it. Excluding the two support-only prims restored the GT detour and open-workspace runs while the independent evaluator retained the physical floor. | `45476e8` [GT floor comparison and native results](https://github.com/BuilderCrafter/robot-skill-stack/blob/45476e87dd9ae2b813aac5204a14a4076d9a9840/docs/validation.md) |

The integration manifest identifies large camera inputs, traces and logs held under
`outputs/main-integration-20261122/` in the research checkout. The control report records results
from the reviewed `phase3a-frame-feedback.zip` workstation upload. That upload is external evidence.
The report preserves its numerical findings in Git.

## Earlier implementations

The `archive/perception-v2-pre-phase-2` tag preserves the earlier learned perception and training
tools. The Phase 4B documentation tree records the original installation, frame-feedback controller,
held-state, WorldModel and GUI work. The last documentation tree before this consolidation preserves
the full text of every retired guide.
[Phase 1 baseline](https://github.com/BuilderCrafter/robot-skill-stack/blob/a3dcb95712823f9be18ac148f7d5a54cea43607b/docs/phase_1_baseline.md)
·
[Phase 4B records](https://github.com/BuilderCrafter/robot-skill-stack/tree/1f53ed8c21f13280996206c3563dd1b12e422fba/docs)
·
[Pre-consolidation documentation](https://github.com/BuilderCrafter/robot-skill-stack/tree/25e594353aa299094eb8c0cc3f76264629022fd4/docs)
