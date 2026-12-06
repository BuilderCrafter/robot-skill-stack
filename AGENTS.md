# Robot Skill Stack — Development guidelines

Develop for the master's thesis demonstration of the Franka Panda in Isaac Sim. The remaining work
is final feature completion, bug fixes and validation on the university workstation. Keep each
change tied to a supported scenario or a reproducible failure.

## Architecture and experimental assumptions

- **Semantic observations.** Keep V1 and multiview as separate, interchangeable algorithms that
  publish the same observation contract. Ground truth can also provide observations. The persistent
  WorldModel owns object identity, visibility and held state and supplies them to skills and the GUI.
  Select the semantic source and spatial-mapping source independently in the scene profile.
- **Spatial mapping.** Every initialized runtime maintains occupancy independently of semantics.
  Place checks one fresh mapping view before motion, permits UNKNOWN cells within bounds, and
  rejects known occupancy conflicts. Spatial mapping supplies every environmental obstacle box for
  global planning. Only global motion needs obstacle extraction. Keep inferred RGB-D boxes opt-in.
  The grid bounds limit coverage. Voxelization, approximate boxes and bounded
  obstacle selection limit the detail a planner receives. Preserve original exposure timestamps,
  simulation generations and evidence expiry. Require measured support for inferred geometry.
- **Robot self-filtering.** Treat robot meshes, scale, link structure and mesh-to-body transforms
  as fixed for a runtime session. Reinitialize after editing geometry. Link poses change with
  motion. The Isaac adapter samples them after physics steps and matches the pose to each camera
  exposure. Keep generalized numerical mapping and filtering independent of Isaac APIs, Franka
  geometry and Franka joint names. Compatible robots can supply their own meshes and poses.
- **Manipulation and motion.** The GUI and behavior trees call skills through the same asynchronous
  runtime. The Isaac integration owns the Franka backend, articulation, camera lifecycle and Lula
  resources. Use direct RMPflow for Pick and Place. Global motion is limited to empty-gripper,
  free-space moves in a static scene. The planner represents the fixed horizontal physical floor
  at world Z = 0 and checks the mounted base against mapped obstacles. Use only the project-owned
  Franka collision model. Each measured finger position and each available native finger target
  must stay within 1–5 mm per finger.

## Making changes

Read the affected entry point and its callers. Prefer small, readable implementations using the
existing data types, ordinary Python and NumPy. Keep coordinate frames, units and timing explicit.
Keep generalized numerical algorithms and skill logic SDK-free. Add abstractions, instrumentation
or research tools only when a specific experiment or failure needs them.

Preserve source admission, collision checks, cancellation and controller ownership before further
motion commands. Keep RGB-D input independent of ground-truth evaluation. Report missing evidence
and rejected requests as such. Preserve meaningful acceptance criteria when investigating failures.

Use the existing Isaac Sim 5.1.0-rc.19, Python 3.11, pinned dependencies and repository launchers.
Keep the SDK and machine configuration intact. Use the scene's declared camera, ray, voxel and
freshness budgets. Run one Isaac instance at a time. [Workstation setup and launch](README.md) ·
[Scene profiles and budgets](docs/configuration.md)

## Validation, evidence and Git

- Match checks to the change. Review documentation links and commands and run `git diff --check`
  for documentation edits. Use focused unit tests for numerical changes and the relevant native
  group for simulator lifecycle or motion changes. Reserve the full suite for integration milestones.
- Inspect scenario JSON and logs as well as process exits. Report failures, source freshness and
  the limits of sampled evidence. Zero reported contacts alone cannot establish continuous safety.
  [Acceptance commands and results](docs/validation.md)
- Update the existing technical guide when behavior or usage changes. Preserve significant
  experimental findings with the tested revision, conditions and artifact location. Use the
  existing research history for durable evidence and the change summary for routine work.
  [Architecture](docs/architecture.md) · [Research history](docs/history.md)
- Inspect the working tree and preserve user changes. Keep commits scoped to the task. Preserve
  historical research branches and tags. Publishing, merging, deleting branches or rewriting
  history requires explicit user approval.
