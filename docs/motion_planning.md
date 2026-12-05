# Motion planning

Direct RMPflow is the default for manipulation. Global RRT freezes one spatial
mapping publication per request. Both ground truth and RGB-D use the same Lula
planner and executor. Every global request uses the calibrated Franka description
in `config/motion/franka_enhanced_v4_2.yaml` and its matching JSON certificate.
RRT, IK/FK, trajectory generation and collision inspection share this geometry.
Each measured finger position and each available native position target must
remain within 1–5 mm from admission through execution.

## Configuration

For ground truth, enable `[spatial_mapping]` with `source = "ground_truth"`
and set `[motion].strategy = "global"`. GT acquisition skips the configured
exclusions, the robot subtree and the two authored floor prims that Lula
already represents at world Z = 0.
The worker rasterizes the configured workspace and publishes selected occupied
cuboids. Obstacles can be clipped at the bounds or omitted by occupancy filtering
and the selection budget.
An accepted empty packet leaves the physical floor as the only obstacle.
Before the first GT publication, the request waits for up to five seconds.

For RGB-D:

```toml
[motion]
strategy = "global"

[spatial_mapping]
enabled = true
source = "rgbd"
obstacle_representation = "reconstructed"
max_obstacles = 64
automatic_robot_filter = true
update_hz = 2.0
stale_after = 1.0
max_frame_age = 1.0
evidence_ttl = 5.0
```

Use the existing two-camera configuration and mapping bounds; the nominal
acceptance fixture retains 640×480, 1,024 shared rays, 10 mm voxels, semantic 5 Hz,
mapping 2 Hz, seed 123456 and 10,000 iterations. Camera paths may be inherited
from the selected semantic RGB-D source. GT semantics require explicit mapping
camera paths. See [configuration](configuration.md).

`occupied` remains the default RGB-D representation and uses the original
selected occupied cuboids. It does not complete hidden obstacle volume.
`reconstructed` requires global frozen RGB-D and a budget of exactly 64 proxies.
It uses measured static yaw boxes only when all six face bounds, calibrated
visibility/edge witnesses, robot exclusion and FREE contradictions
pass the existing qualification rules. Unsupported hidden bounds are refused.

Every original selected cuboid must be retained or proven contained by all eight
corners in a qualified box. Floor cuboids are protected. The combined camera
world must remain within 64 mapped boxes. Lula adds a 50 m floor cube centered
below the robot base, with its top at world Z = 0. Moving-link collision spheres
must stay inside its lateral and lower bounds. The mounted base can touch the
floor. Mapped floor voxels receive the same base-clearance check as other boxes.
This preserves the selected occupied union; bounded extraction may still omit
other observed occupied detail and reports that limitation.

## Execution and limitations

The selected planner obtains its own ordinary IK. Joint limits, self-collision,
fixed-base guard, route/spline checks, trajectory limits, tracking bounds,
settling and cancellation remain active. Planning uses one
fixed-time snapshot, with zero active-world refreshes. It is not dynamic obstacle
avoidance. Intended-contact and carrying restrictions remain; direct is the
ordinary Pick/Place baseline. Home is not intrinsically a collision-safe target.

Before the physics reset and Home capture, the Franka factory requests at least
255 TGS position iterations in the USD session layer. The request persists
through motion, holding and runtime shutdown. PGS keeps its articulation settings.
Global motion still requires terminal joint speeds at or below 0.01 rad/s for
0.25 continuous simulation seconds within the three-second settling budget.
[Native solver comparison](physx-solver-accuracy.md)

Reconstructed RGB-D uses bounded cooperative admission and the original strict
<1 s source freshness. Original acquisition timestamps are never refreshed to
make an archived or stale world eligible. Failure does not select GT, direct or
another exposure silently. The retired reactive obstacle strategy is rejected
by MotionConfig.

The original nominal partial scene has demonstrated genuine RGB-D obstacle-induced
RRT detours and actual motion. This is not general scene reliability:

- Floor observations may conservatively reject the fixed robot base.
- Incomplete/contradictory surfaces or unsupported hidden bounds reject geometry.
- Sparse evidence can require 65 proxies and exceed the unchanged 64 limit.
- Mapping throughput and freshness headroom remain limited.
- Later observations in a persistent session may refuse a return movement.

The native acceptance fixtures cover a GT obstacle detour, a GT open-workspace
movement and a reconstructed RGB-D detour. The independent physical veto
checks the actual USD floor and fixtures before execution. See
[native validation](validation.md).

Run the sequential native checks with
`./run_isaac_python.sh scripts/run_all_regressions.py --group global --artifacts-dir outputs/global`.
The source branch preserves the full historical research record; it is not a
runtime dependency. See [validation](validation.md) and [integration](integration-rgbd-global-rrt.md).
