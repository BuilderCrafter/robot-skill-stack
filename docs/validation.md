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

## Seven native cases and latest evidence

The test consolidation at
[`25e5943`](https://github.com/BuilderCrafter/robot-skill-stack/commit/25e594353aa299094eb8c0cc3f76264629022fd4)
passed architecture and syntax checks and all 316 SDK-free tests. Five native cases ran against the
cleaned implementation. The last two rows give the earlier measurements used at that checkpoint.

| Group / case | Status at consolidation | What was measured |
|---|---|---|
| Perception / V1 playground | **Passed** | Cube center and dimension errors were 1.44 and 1.85 mm. After displacement the original ID was reacquired within 1.71 mm. |
| Perception / live multiview | **Failed twice** | Both cameras supported four accurate static objects. On the final run age reached 1.167 s, and the large sphere was missing on 58 of 586 arm-motion samples. The group returned exit 1. |
| Manipulation / two cubes | **Passed** | Physical lifts were 92.34 and 91.85 mm. An occupied Place issued zero backend commands and preserved the held ID. Both cubes completed held Home, valid Place and final Home, with placement errors of 18.09 and 10.94 mm. |
| Spatial mapping / sources and lifecycle | **Passed** | GT and RGB-D published 28,296 and 512 occupied voxels. All 33 robot-only hits from the matched exposures were absent from the published map. Filter failure, recovery, Stop/Play, reinitialization and closure were exercised. PhysX logged invalidated-view messages during the transition. |
| Global / GT obstacle detour | **Passed** | The independent veto rejected the straight control. The executed detour ended 0.88 mm from target with zero reported contacts over 109 observed physics steps. |
| Global / RGB-D reconstructed detour | **Earlier pass, not rerun** | The mapped route passed and the straight control was vetoed. Endpoint error was 1.29 mm with zero reported contacts over 137 observed physics steps. |
| Global / GT open workspace | **Earlier pass, not rerun** | Endpoint error was 1.01 mm with zero reported contacts over 87 observed physics steps. |

For global acceptance, the planner selects its ordinary mapping publication and IK solution. A
test-only evaluator uses independent forward kinematics, PhysX cooked robot geometry, and physical
scene colliders including the actual floor. It can veto the selected route or trajectory before arm
commands. For detours it also evaluates the straight control between the same endpoints. The test
records movement, endpoint accuracy, contacts, sampling coverage and resource closure. These
observations cover the sampled runs. [Global harness](../tests/isaac/test_global_planning.py) ·
[Physical evaluator](../tests/support/global_physical.py)

On the validation VM the consolidation receipts are under `outputs/native-phase2-WHutHg/`. Earlier
RGB-D and open-workspace receipts are `outputs/mapped-global-phase2-e4Gtnr/rgbd.json` and
`outputs/gt-floor-fix-9oLYK8/open.json`. These are local artifacts. Continuous live multiview
visibility, complete multiview manipulation and final workstation GUI operation remain open
validation items. [Earlier published results](history.md)
