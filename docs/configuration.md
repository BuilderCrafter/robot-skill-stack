# Scene configuration

Open a USD scene in Isaac, then select one complete TOML profile in the Robot Skill Stack panel.
Prim paths refer to the open stage. The profile selects the semantic source, mapping source and
motion strategy independently within the constraints below. Release the held object and press
**Shutdown Runtime** before selecting or editing a profile. **Initialize Runtime** rereads the TOML
and reuses the compatible stage and robot.

| Starting point | Stage | Purpose |
|---|---|---|
| [Playground profile](../config/scenes/playground.toml) | [Playground](../scenes/playground.usd) | V1, one camera, direct manipulation. Contains the optional ground-truth object definitions. |
| [Multiview profile](../config/scenes/multiview_perception_final.toml) | [Four-object demonstration](../scenes/multiview_perception_final.usda) | Two cameras, two boxes and two spheres, direct motion. |
| [RGB-D global acceptance profile](../tests/fixtures/global_rgbd_partial.toml) | Four-object stage with test fixtures installed by the harness | Complete example of reconstructed global planning. The global regression group creates the physical detour fixture. |

## TOML sections

| Section | Settings and meaning |
|---|---|
| `[robot]` | `backend = "franka"` and absolute `prim_path`, normally `"/Franka"`. |
| `[scene]` | `support_plane_z`, `workspace_min` and `workspace_max` define the support and semantic workspace in world meters. Mapping has separate bounds. |
| `[world]` | `provider` selects `"perception"`, `"multi_view"` or `"ground_truth"`. Optional `update_hz` targets acquisition. Camera semantics default to 5 Hz. GT defaults to each physics callback. `stale_object_ttl` defaults to 15 s. |
| `[perception]` | V1 requires `camera_prim_path`. `resolution` defaults to `[640, 480]`. |
| `[multi_view]` | Set `camera_prim_paths` to one or more distinct absolute USD camera paths. Defaults include `resolution = [640, 480]`, `max_skew = 0.025` s, `stride = 2` and `voxel_size = 0.002` m. All listed cameras must supply an eligible exposure. |
| `[ground_truth]` | GT semantics require `objects_root`. Optional `[ground_truth.objects.<id>]` entries specify `prim_path` and may override `size` and `graspable`. |
| `[spatial_mapping]` | Always initialized. `source` selects `"ground_truth"` (default when omitted) or `"rgbd"`. `bounds_min`, `bounds_max`, `voxel_size` and the sampling budgets define coverage. The default mapping rate is 2 Hz. On the showcase branch, `extract_obstacles = true` explicitly requests cuboids with direct motion. [Showcase profiles and display settings](showcase.md) |
| `[motion]` | `strategy` selects `"direct"` (default) or `"global"`. Global defaults to `rrt_seed = 123456` and `rrt_max_iterations = 10000`. |

When migrating an older profile, remove the retired `enabled` key from `[spatial_mapping]`.
Omitting the entire section selects the default GT map. The shipped camera demos explicitly select
robot-filtered RGB-D mapping and inherit their semantic camera paths.
For semantic GT, set `[world].provider = "ground_truth"` in a copy of the playground profile.
Either select ground-truth mapping too, or supply explicit mapping camera paths for RGB-D.

The provider keeps the lowercased `object_id` custom data or prim name as the object ID. An explicit
`class_name` on that object takes precedence. Otherwise USD Cube, Sphere and Cylinder schemas
publish `cube`, `sphere` and `cylinder`. An Xform can wrap one geometric prim, including through a
composed reference. Untagged meshes, empty wrappers and wrappers with multiple geometric prims
publish `unknown`. The playground's five-centimetre cube is a USD Mesh with an explicit `cube` class.

For ground truth, `WorldObject.size` gives world-aligned spans in metres. Box dimensions in
`geometry.box_size` follow the box axes at its published yaw, normalized to [0°, 90°).
An optional `[ground_truth.objects.<id>].size` supplies physical XYZ dimensions along the
geometric prim's axes in metres, including scale. A single wrapped primitive uses its composed
world transform. Spheres require equal diameters and cylinders require equal radial diameters.
Sheared or otherwise unrepresentable shapes retain their semantic class and publish unknown grasp geometry.

For a one-camera multiview trial, copy the multiview profile and keep one existing path in `[multi_view].camera_prim_paths`. A singleton still runs the multiview algorithm and
requires a distinct exposure for each update.

## Global planning profiles

For GT obstacles, replace the existing mapping section in a copy of the playground profile and
add the motion section below. The cube's semantic observations still come from V1.

```toml
[motion]
strategy = "global"

[spatial_mapping]
source = "ground_truth"
```

For RGB-D, start with the complete acceptance profile linked above. Both RGB-D global motion and
occupancy-based Place require `automatic_robot_filter = true`. Omitted RGB-D
mapping camera paths inherit the semantic camera paths. With GT semantics, specify
`[spatial_mapping].camera_prim_paths` explicitly. Shared paths reuse the same cameras.

The default `obstacle_representation = "occupied"` supports `max_obstacles` from 1 to 128, default
64. Experimental `"reconstructed"` requires RGB-D and exactly 64 boxes. The nominal RGB-D profile
uses 10 mm mapping voxels, stride 8, 1,024 rays shared across cameras, a one-second frame-age and
freshness limit, and a five-second evidence lifetime. Requested sampling rates do not guarantee
publication throughput.

The loader validates the selected sources and resolves inherited camera paths.
[Scene loader](../robot_skill_stack/integrations/isaac/config.py) ·
[Perception settings](../robot_skill_stack/world/perception/config.py) ·
[Mapping settings](../robot_skill_stack/world/spatial_mapping/config.py)
