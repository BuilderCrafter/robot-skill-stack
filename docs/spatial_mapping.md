# Spatial mapping

Spatial mapping estimates which parts of a bounded world-space grid are occupied, free or unknown.
Every runtime starts the service. When perception and mapping share a camera, both can read the
same immutable exposure with its original timestamp. Each consumer independently admits inputs
and publishes results. Place queries occupancy directly. The global planner gets all environmental
obstacle boxes from this service. Lula also registers the fixed physical floor at world Z = 0.
[MappingService and read views](../robot_skill_stack/world/spatial_mapping/runtime.py)

## How a voxel gets its state

| Source | Observation and update | Meaning of free space |
|---|---|---|
| Ground truth | Isaac traverses active USD geometry, excluding the robot, configured subtrees and noncolliding guides. Cubes, spheres and cylinders retain their affine shape. Other Gprims use conservative world-axis bounds. The worker rasterizes these into a replacement grid. | Cells outside the rasterized geometry in the configured grid are free for that publication. |
| RGB-D | The worker samples calibrated depth rays across the configured cameras. Traversed cells receive miss evidence and valid surface endpoints receive hit evidence. Votes are deduplicated per update, with hits taking priority in a shared cell. | Only observed ray paths provide free evidence. Occlusion, sparse sampling and the shared ray budget leave much of the grid unknown. |

GT acquisition skips exactly `/World/GroundPlane/CollisionMesh` and
`/World/GroundPlane/CollisionPlane` before rasterization along with the configured exclusions.
Place and Lula account for this horizontal floor separately. Other low geometry remains in the map.
[GT acquisition](../robot_skill_stack/integrations/isaac/spatial_mapping/ground_truth.py)

RGB-D accumulates clamped log odds. A query returns `OCCUPIED`, `FREE` or `UNKNOWN` inside the grid,
and `OUT_OF_BOUNDS` outside it. Unobserved cells, inconclusive evidence and expired cells are
unknown. Each cell has its own last-observed time. The nominal evidence lifetime is 5 s, whereas a
placement or global RGB-D publication must also satisfy the original frame-age limit (1 s in the
supplied profiles). Place requires healthy occupancy from the current generation. Both its source
and its original observation must be fresh. Direct MoveToPose, Home and Pick do not require a
fresh map. Place and global planning refuse an unavailable map.
Locally expired voxels in a healthy map remain UNKNOWN. Reading a snapshot renews neither clock.
[Occupancy](../robot_skill_stack/world/spatial_mapping/occupancy.py) ·
[RGB-D ray integration](../robot_skill_stack/world/spatial_mapping/rgbd.py)

## Robot self-filtering

At initialization the Isaac adapter caches the Franka's visible triangle meshes, scale and
mesh-to-body transforms. Reinitialize after editing the robot geometry. During simulation it records
rigid-body poses after physics steps. For each camera it matches a pose to the **simulation time of
that exposure** within the configured tolerance. The worker intersects selected camera rays with the
robot meshes at those poses and removes depth returns consistent with the robot. Missing pose
evidence can invalidate mapping while semantic observations continue.
[Isaac pose and mesh acquisition](../robot_skill_stack/integrations/isaac/spatial_mapping/robot_filter.py)
· [Numerical filter](../robot_skill_stack/world/spatial_mapping/robot_filter.py)

## From occupancy to obstacle boxes

1. For global motion the worker selects supported, unexpired occupied cells. Repeated
   high-confidence RGB-D hits can retain isolated cells. It merges contiguous runs into axis-aligned
   cuboids without filling unknown or free gaps. Larger hazards take priority over floor cells when
   the budget is tight. The budget can omit observed detail.
2. Both sources publish the same `ObstacleBox` type. Its fields specify an ID, world center and
   dimensions in meters, WXYZ orientation and an expiration time. For a merged occupied box, the
   oldest contributing cell sets the deadline. The enclosing `MappingReadView` carries the
   timestamp, generation, revision and any original camera records.
   [Extraction and data types](../robot_skill_stack/world/spatial_mapping/obstacles.py)
3. Experimental RGB-D reconstruction uses dense depth from the same exposures to fit static
   yaw-aligned boxes. Each of the six bounds needs surface or calibrated boundary evidence. Missing
   bounds, robot-connected candidates and contradictory free rays can reject the result. Combining
   geometry keeps every selected floor cuboid. It removes another selected cuboid only when all
   eight corners fit inside a qualified box. The combined set must fit within 64 boxes.
   [Six-face qualification](../robot_skill_stack/world/spatial_mapping/box_geometry.py) ·
   [Combination rule](../robot_skill_stack/world/spatial_mapping/reconstruction.py)

The preserved union covers the **selected** occupied cells. It cannot cover unseen surfaces,
geometry outside the grid or cells that extraction omitted. Even a measured floor return can
intersect the conservative base enclosure and cause a refusal.
[Planning admission](motion_planning.md) · [Configuration and budgets](configuration.md)
