# Camera, perception and spatial mapping showcase

On the `showcase` branch, run this command once from the repository root in the university Ubuntu desktop session. It requires a desktop Python 3.11 with `venv` support and the system OpenGL and OpenMP runtime libraries. The installer can also find an existing Python 3.11 through `uv`. To select an interpreter explicitly, set `SHOWCASE_PYTHON` to its path. The installer places NumPy 1.26.4, desktop OpenCV and CPU Open3D under `.venv/showcase`. [Version pins](../requirements-showcase.txt)

```bash
./scripts/install_showcase_viewers.sh
```

Launch Isaac with `./run_isaac_sim.sh`, open the matching stage, select **Scene Profile** and press **Initialize Runtime**. With the timeline playing, each window opens when it has its first displayable data. The windows use the current desktop and can be viewed through AnyDesk.

| Demo | Stage and profile | What to look for |
|---|---|---|
| V1 | [Playground](../scenes/playground.usd) · [Showcase V1](../config/scenes/showcase_v1.toml) | Compare a colored mask with the corresponding measured 3D points and fitted wireframe. |
| Ground truth | [Playground](../scenes/playground.usd) · [Showcase ground truth](../config/scenes/showcase_ground_truth.toml) | Open just the mapping window to inspect occupancy, extracted cuboids and the latest Place decision. |
| Multiview | [Multiview perception](../scenes/multiview_perception_final.usda) · [Showcase multiview](../config/scenes/showcase_multiview.toml) | Compare both camera rows with the fused cloud. Colored points identify individual object candidates. |

## Scene settings

The master switch defaults to `false`. Each channel defaults to `true` and the viewer uses only channels its sources can supply. These are the V1 profile settings. For multiview the supplied profile sets `segmentation = false` and `fused_cloud = true`.

```toml
[visualization]
enabled = true
update_hz = 2.0

[visualization.camera]
rgb = true
depth = true
segmentation = true

[visualization.perception]
fused_cloud = false
object_clouds = true
fitted_primitives = true

[visualization.mapping]
occupied_voxels = true
obstacle_boxes = true
placement_candidates = true
```

Ground-truth semantics with RGB-D mapping can display the mapping cameras' images. The mapping viewer works with either mapping source and every semantic provider. With ground truth for both sources, only the mapping window opens. Turn off all three mapping channels to suppress it. A shared camera appears once. Mapping cameras with distinct paths appear in their own rows.

## Reading the displays

- Each camera row names its camera and shows the latest available enabled channels. Depth uses a fixed 0.2–2.0 m scale. Near is purple, far is yellow, positive values outside the range saturate, and invalid returns are black.
- V1 masks come from accepted discovery results. RGB/depth and masks each carry their original monotonic acquisition time in seconds. A slower semantic result can describe an earlier exposure than the adjacent live image.
- Object points and their fits are in world coordinates. Colors identify candidates within a result and can change between results. A matching wireframe shows the estimated box, sphere or cylinder. Unknown shapes show their measured points only. Multiview fits with unverified shape parameters have a gray wireframe. Its fused measurements are dark gray and carry no per-point camera attribution.
- In either 3D window, drag to rotate, scroll to zoom, and Ctrl-drag to pan. Close a window to dismiss it for the current run. Stop/Play or reinitializing the runtime starts a fresh viewer session. [Open3D controls](https://www.open3d.org/docs/release/tutorial/visualization/visualization.html)

## Mapping and placement demonstration

| In the mapping window | Meaning |
|---|---|
| Blue cubes with gaps in their edges | Occupied cells from the accepted grid, at their world coordinates and clipped extents. Free and unknown cells are both blank. Above 8,192 occupied cells, the display samples 8,192 evenly through grid-index order. Place still queries the full grid. |
| Continuous gold wireframes | The selected cuboids in the published obstacle packet. The extractor merges and prioritizes supported occupancy within its own budget (64 boxes in these profiles). Blue cells can extend beyond the gold boxes. |
| Small red sphere at the requested center | The occupancy planner rejected this request. Read the Place result for its reason, such as occupied cells, map availability or bounds. |
| Larger green sphere at the requested center | The occupancy planner accepted this center for Place. Reachability, execution and landing verification run later. |
| Red or green wireframe around a marker | The clearance-expanded, floor-clipped bounds reported by the planner. For RGB-D floor contact the planner can skip the support layer inside these bounds. Early rejections may supply only a center. |

The first mapping view frames the configured workspace. Later map and target updates preserve the operator’s zoom and viewing angle.

All three showcase profiles explicitly request the existing extraction product with `[spatial_mapping].extract_obstacles = true`. They use direct motion so Pick and Place are available. In an ordinary direct-motion profile the extraction switch defaults to false. The display switch `obstacle_boxes` only shows a packet that the worker already produces. The mapping switch controls the worker independently of the viewer. Global motion continues to request extraction automatically.

1. Open **Playground** with **showcase_ground_truth.toml**. For a repeatable occupied target outside the semantic object list, optionally add the existing test fixture to the stage session before initialization. Use a static collision cube at `/World/PlacementBlock`, centered at `(0.755, −0.10, 0.0225)` m with dimensions `(0.09, 0.12, 0.045)` m. The GT semantic source enumerates `/World/Objects` and the map includes the block. The ordinary playground file contains no such block. [Fixture geometry and target](../tests/regression/test_multi_object.py)
2. Initialize the runtime, select the playground cube, **Pick**, then **Home**. With the optional block present and visible as blue cells, set **Target XYZ** to `(0.755, −0.070, 0.025)` m and press **Place**. Inspect the red target and the reported rejection. The cube stays held. With the original stage alone, a target outside the map also demonstrates a red refusal.
3. Enter a reachable, unoccupied target for the held cube's center, for example `(0.48, 0.22, 0.025)` m for the 50 mm playground cube. Press **Place** and compare the selected green target with the later skill outcome. For V1 use the same stage and **showcase_v1.toml**. RGB-D occupancy depends on measured returns, so check the cells actually visible at the proposed target.

Place evaluates one requested center per call. The viewer keeps that decision through subsequent map revisions, even if the map becomes unavailable. The next evaluated request replaces it. Precondition failures before occupancy evaluation produce no new decision. A target without finite world coordinates clears the previous marker. Stop/Play or reinitialization clears the session. Map and box evidence disappear on expiry or source invalidation.

## Runtime and verification

Each viewer has its own process and private local socket. A background sender prepares display packets with at most one in flight and one replaceable pending update. The configured rate caps display updates. Camera previews are downsampled to at most 320 pixels wide. The multiview worker can return its existing fused points on sampled results. A stalled or closed viewer can drop previews while robotics processing continues. Missing viewer packages or an unavailable display generate a diagnostic in the launcher output.

Headless Brev checks exercise the numerical data path, bounded handoff, process shutdown and Open3D geometry construction. On the workstation, compare the three layers against the live stage, check marker visibility inside occupied regions, rotate and zoom through updates, and try window dismissal and Stop/Play through AnyDesk. Live responsiveness depends on the workstation and scene.
