# Architecture

The Franka stack has three data paths. A command uses the selected backend, semantic observations
describe objects a skill can act on, and every initialized runtime maintains a separate occupancy
map for placement and global motion.

```text
GUI / behavior tree → RobotRuntime → skill → Franka backend → direct RMPflow or Lula RRT
Camera / USD source → observation batch → WorldModelUpdater → WorldModel → skills and GUI
Camera / USD geometry → MappingService → MappingReadView → occupancy queries for Place
                                                       → obstacle boxes for Lula RRT
```

## Where to start

| Responsibility | Entry point | Inputs and outputs |
|---|---|---|
| Compose a scene | [Isaac bootstrap](../robot_skill_stack/integrations/isaac/bootstrap.py), `await build_runtime(profile_path)` | Validates the TOML and stage prims, constructs the robot, providers, backend and skills, then starts observation callbacks. Returns an `IsaacRuntimeBundle`. |
| Execute a command | [RobotRuntime](../robot_skill_stack/runtime/runtime.py), `execute_async` | Resolves a registered skill and admits one operation at a time. GUI controls and [behavior trees](../robot_skill_stack/orchestration/behavior_trees) call the same skills. |
| Build a detector | [Perception factory](../robot_skill_stack/world/perception/factory.py), `build_perception_provider` | Builds V1 from one camera, or multiview from a rig. Isaac supplies the camera adapters and constructs the separate ground-truth provider. |
| Maintain semantic state | [World model package](../robot_skill_stack/world/model) | The updater applies fresh observations. The model stores identities, geometry, visibility, attachment and placement hints. |
| Publish occupancy | [Spatial mapping package](../robot_skill_stack/world/spatial_mapping), `MappingService` | Publishes fixed-time occupancy views for Place. Global motion requests obstacle products automatically. Showcase profiles can also request them for display. |
| Own simulator resources | [ObservationRuntime](../robot_skill_stack/integrations/isaac/observation_runtime.py) | Coordinates Kit updates, physics callbacks, camera sharing, worker publication and timeline changes. |

The SDK-free modules under `world`, `manipulation`, `runtime` and `orchestration` contain the
numerical algorithms and skill logic. Isaac adapters own USD, cameras, articulation handles and Lula
calls. Shared depth frames, projection and geometry utilities live in
[world/common](../robot_skill_stack/world/common).

## Acquisition and lifetime

Ground-truth semantics publish at startup and on physics callbacks. Camera semantics and mapping run
on Kit updates. When both use the same camera, the frame pool can supply the same immutable exposure
to both consumers. Each consumer admits its own batch. The render timestamp identifies the exposure
in simulation time, and the original monotonic acquisition time determines freshness.

Numerical perception and mapping jobs run in bounded worker processes with one active job and a
replaceable pending job. Semantic association and WorldModel updates run on the owner thread.
Context revisions protect held and recently placed identities when work completes late. Mapping
publishes its own generation and revision independently of semantic IDs.

Stop invalidates pending camera and mapping work. Play requires new exposures and, for robot
filtering, fresh body poses. Closing the bundle releases motion resources, subscriptions, workers
and owned cameras. Startup failures clean up partially constructed resources. See
[perception](perception.md) and [mapping](spatial_mapping.md) for what each publication guarantees.
