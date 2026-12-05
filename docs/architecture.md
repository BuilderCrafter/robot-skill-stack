# Architecture

The production composition is:

```text
GUI / Behavior Trees
  → RobotRuntime → registered skills → ManipulationBackend → MotionStrategy
Semantic observations → WorldModelUpdater → WorldModel → skills / GUI
GT or RGB-D observations → MappingService → MappingReadView with obstacle boxes → GlobalRrtStrategy
```

`common`, `runtime`, `world`, `manipulation` and `orchestration`
remain SDK-free. Isaac adapters assemble the existing contracts in
`integrations/isaac/bootstrap.py`; the GUI invokes that same asynchronous builder.
There is no plugin framework or alternate motion executor.

`world/perception/` exposes `PerceptionConfig`, `MultiViewConfig` and
`build_perception_provider(kind, source, *, scene, settings=None)`.
`world.provider` selects `perception` (V1) or `multi_view`; each algorithm lives
independently under `perception/v1/` or `perception/multiview/`. Shared camera and
geometric operations live in `world/common/`. `SceneConfig` and TOML loading stay
in the Isaac integration and reuse the canonical perception configuration types.
Isaac initializes cameras, waits the existing 60 updates, then passes the camera
or rig to the semantic builder. Ground truth keeps its separate Isaac constructor.

Use `world.spatial_mapping` for `SpatialMappingConfig`, the direct `MappingService`
constructor, mapping inputs/read views, occupancy queries and obstacle packets.
Use `world.model` for `WorldModel`, `WorldModelUpdater`, observations, contexts,
entities and primitive geometry contracts. External composition uses these public
exports; implementation modules import their dependencies from defining modules.
`SceneConfig` reuses the canonical mapping configuration. Isaac keeps its existing
5 Hz semantic default; worker scheduling and publication rules are unchanged.

## Commands and manipulation

RobotRuntime admits one asynchronous command. Cancellation propagates through
skills and backend ownership. Direct RMPflow is the default strategy and retains
Pick, Place, Home, grasp/loss checks, held-state policy, release and recovery.
Franka-specific joint mapping lives in the Isaac motion adapter; generic route
validation accepts explicit named joints.

Static global motion uses `GlobalRrtStrategy` and `LulaGlobalPlanner`, with ordinary
Lula IK, one pinned mapping publication, joint/route/spline validation, tracking
checks, terminal settling and final hold. The strategy and planner share one
certified Franka collision model per request. Ground-truth global motion uses
the occupied cuboids from the configured mapping workspace. Planner resources
close in the existing cleanup path.
The optional reactive obstacle strategy and registry are retired. Direct RMPflow
continues to use its ordinary controller.

## Acquisition and workers

`ObservationRuntime` owns the observation callbacks for every source. Ground truth
publishes once at startup and then on physics steps, using simulation time for
a configured rate. Camera semantics and spatial mapping use Kit updates and
monotonic deadlines. `WorldModelUpdater` applies observations and expires stale
objects. Closing the runtime releases the callbacks and workers before closing
the semantic provider and its cameras. A `SharedFramePool` shares original exposures between semantic perception and
mapping. SDK-free processors run in bounded persistent child interpreters through
`ProcessWorker`: one running job and one replaceable pending job. Immutable arrays
and explicit generation/revision barriers prevent mutable aliasing or publication
of invalidated results. No worker owns SDK handles.

Semantic association and WorldModel mutation remain on the owner thread. Held
identity, hints and observation-context revisions invalidate obsolete association
results. Spatial Mapping publishes separate occupancy; it does not replace the
semantic WorldModel or automatically make UNKNOWN space FREE.

RGB-D mapping prepares synchronized robot exclusion from actual robot poses and
cooked geometry. Projection, FREE/OCCUPIED evidence, bounded occupied-cuboid
extraction and optional measured-box qualification run in the existing mapping
worker. No standalone synchronous mapping factory or second mapping pipeline is
used by the GUI/runtime.

## RGB-D global planning

RGB-D global planning requires enabled mapping with automatic robot filtering.
Reconstructed mode waits cooperatively, within the existing
five-second admission deadline, for the first new accepted publication. It then
captures once with the original strict one-second freshness check. It does not
search for a favorably qualified exposure or retry a rejected source.

The immutable frozen world retains generation, revision, original timestamps,
calibration, occupied evidence and uncertainty. The occupied representation uses
selected cell cuboids. Reconstructed mode adds qualified measured boxes and
subsumes original cuboids only with the existing all-eight-corner proof. Protected
floor evidence and the 64-camera-proxy limit remain. Lula registers the selected
boxes directly, together with a fixed horizontal floor at world Z = 0.
Invalid, stale, contradictory or unqualified sources fail explicitly, with no
GT/direct fallback. See [motion planning](motion_planning.md).

## Lifecycle

Bootstrap initializes the selected source, backend, workers and shared cameras,
then registers the completed bundle. Partial startup closes constructed resources.
Stop/Play invalidates generations and refreshes synchronized robot information;
late completions cannot revive old data. Shutdown removes subscriptions/callbacks,
closes mapping/semantic workers and releases motion resources. Reinitialization
uses distinct owners. GUI controls delegate to these existing lifecycle paths.

Run `scripts/check_architecture.py` and the [retained regressions](validation.md)
when changing composition, source publication or lifecycle handling.
