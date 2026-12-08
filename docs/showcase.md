# Robot Skill Stack showcase

On the `showcase` branch, run this command once from the repository root in the university Ubuntu desktop session. It requires a desktop Python 3.11 with `venv` support and the system OpenGL and OpenMP runtime libraries. The installer can also find an existing Python 3.11 through `uv`. To select an interpreter explicitly, set `SHOWCASE_PYTHON` to its path. The installer places NumPy 1.26.4, desktop OpenCV and CPU Open3D under `.venv/showcase`. [Version pins](../requirements-showcase.txt)

```bash
./scripts/install_showcase_viewers.sh
```

Launch the extension with `./run_isaac_sim.sh`, open the stage, select **Scene Profile**, then press **Initialize Runtime**. With the timeline playing, each viewer opens on the current desktop when it has data and can be viewed through AnyDesk.

To switch profiles on the same stage and robot, finish the active skill, release any held object and press **Shutdown Runtime**. The viewers and workers close. Select another compatible profile or edit the current TOML on disk, then press **Initialize Runtime**. The new session uses the visualization settings from that file.

| Demonstration | Isaac stage | TOML profile | Automatic viewers | Suggested action |
|---|---|---|---|---|
| V1 perception | [Playground](../scenes/playground.usd) | [showcase_v1](../config/scenes/showcase_v1.toml) | Camera, perception, mapping | Compare the cube's mask with its measured points and fitted wireframe. |
| Multiview perception | [Four-object stage](../scenes/multiview_perception_final.usda) | [showcase_multiview](../config/scenes/showcase_multiview.toml) | Camera, perception, mapping | Compare both camera rows, the fused cloud and the individual fits. |
| Ground-truth spatial mapping | [Playground](../scenes/playground.usd) | [showcase_ground_truth](../config/scenes/showcase_ground_truth.toml) | Mapping | Compare a known stage obstacle with its occupied cells and selected cuboid. |
| RGB-D mapping and placement | [Playground](../scenes/playground.usd) | [showcase_v1](../config/scenes/showcase_v1.toml) | Camera, perception, mapping | Pick and Home, then request an occupied and a clear target. |
| Global obstacle-aware motion | [Detour stage](../scenes/showcase_global.usda) | [showcase_global](../config/scenes/showcase_global.toml) | Mapping | Move the empty gripper across the post using the sequence below. |

## Scene settings

The master switch defaults to `false` and the display rate defaults to 2 Hz. Set any channel to `false` to hide it. Camera, perception and mapping channels default to `true`. The planned path defaults to `false`. Only applicable sources open viewers. The example lists every switch.

```toml
[visualization]
enabled = true
update_hz = 2.0

[visualization.camera]
rgb = true
depth = true
segmentation = true

[visualization.perception]
fused_cloud = true
object_clouds = true
fitted_primitives = true

[visualization.mapping]
occupied_voxels = true
obstacle_boxes = true
placement_candidates = true

[visualization.motion]
planned_path = true  # global motion only
```

Ground-truth semantics with RGB-D mapping can display the mapping cameras' images. The mapping viewer works with either mapping source and every semantic provider. With ground truth for both sources, only the mapping window opens. For a path-only display, select global motion, enable `planned_path`, and disable all camera, perception and mapping channels. A shared camera appears once. Mapping cameras with distinct paths appear in their own rows.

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
| Magenta polyline, white start, cyan end | The accepted timed trajectory sampled at the configured end-effector frame in world meters. An already-at-goal request has one white marker. |

The first mapping view frames the configured workspace. Later map, target and path updates preserve zoom and viewing angle.

The three direct-motion profiles explicitly request the existing extraction product with `[spatial_mapping].extract_obstacles = true`. They support Pick and Place. In an ordinary direct-motion profile the extraction switch defaults to false. The display switch `obstacle_boxes` only shows a packet that the worker already produces. The mapping switch controls the worker independently of the viewer. Global motion continues to request extraction automatically.

1. Open **Playground** with **showcase_ground_truth.toml**. For a repeatable occupied target outside the semantic object list, optionally add the existing test fixture to the stage session before initialization. Use a static collision cube at `/World/PlacementBlock`, centered at `(0.755, −0.10, 0.0225)` m with dimensions `(0.09, 0.12, 0.045)` m. The GT semantic source enumerates `/World/Objects` and the map includes the block. The ordinary playground file contains no such block. [Fixture geometry and target](../tests/regression/test_multi_object.py)
2. Initialize the runtime, select the playground cube, **Pick**, then **Home**. With the optional block present and visible as blue cells, set **Target XYZ** to `(0.755, −0.070, 0.025)` m and press **Place**. Inspect the red target and the reported rejection. The cube stays held. With the original stage alone, a target outside the map also demonstrates a red refusal.
3. Enter a reachable, unoccupied target for the held cube's center, for example `(0.48, 0.22, 0.025)` m for the 50 mm playground cube. Press **Place** and compare the selected green target with the later skill outcome. For V1 use the same stage and **showcase_v1.toml**. RGB-D occupancy depends on measured returns, so check the cells actually visible at the proposed target.

Place evaluates one requested center per call. The viewer keeps that decision through subsequent map revisions, even if the map becomes unavailable. The next evaluated request replaces it. Precondition failures before occupancy evaluation produce no new decision. A target without finite world coordinates clears the previous marker. Stop/Play or reinitialization clears the session. Map and box evidence disappear on expiry or source invalidation.

## Global motion demonstration

1. Open the **Detour stage** and initialize **showcase_global.toml**. This thin scene layer reuses the multiview acceptance stage and the post and occluder from the GT detour. The fixtures start parked above the mapping volume. Global motion requires an empty gripper with each measured finger and available drive target between 1 and 5 mm. Use **Move To** for this demo. Carrying uses the direct profiles. [Detour geometry](../tests/fixtures/global_partial.json)
2. Enter **Target XYZ** `(0.45, -0.25, 0.35)` m and press **Move To**. After success, with motion idle, select `/World/ReactiveEvaluation` in the Stage panel and change its **Translate Z** from `2` to `0` for this session. Wait until the mapping window shows gold boxes at the fixtures. Leave the geometry fixed for the crossing.
3. Set **Target XYZ** to `(0.45, 0.25, 0.35)` m and press **Move To**. Compare the magenta tool path with the post and the moving arm. The GUI preserves the current tool orientation. The native acceptance harness moves to its start pose using direct motion and an explicit orientation, so the GUI can produce a different route or a planning rejection. Read the actual skill result. [Native acceptance results](validation.md)

A preview uses up to 64 evenly spaced samples including the endpoints. Kit computes FK before sending arm commands. The desktop displays the resulting numbers asynchronously. The packet carries the frozen planning source, generation, revision and acquisition timestamp. The blue and gold layers continue following live publications and can expire while the path remains visible. The polyline follows the **origin of the configured end-effector frame**. Whole-arm collision checking and measured execution are separate.

A new request entering global planning clears the last path, including when planning fails. A validated path remains after execution succeeds or fails. Stop/Play or reinitialization clears the session. Direct RMPflow has no planned-path channel.

To try RGB-D with the same stage, copy the global profile and replace its **entire** `[spatial_mapping]` table with the one in the existing RGB-D acceptance profile. It specifies both cameras, automatic robot filtering, reconstructed obstacles and the existing freshness limits. Set camera RGB and depth to `false` to keep just the mapping window. Gold displays the extracted cuboids. The planner also uses qualified reconstruction when configured. [RGB-D settings](../tests/fixtures/global_rgbd_partial.toml)

## University workstation checklist

- Install the viewers with the command above and launch the existing extension. Open each stage/profile pair in the table. Verify camera, perception and mapping windows appear for the applicable sources.
- Compare object fits, voxel edges and box locations with the stage. Rotate and zoom during updates. Check camera responsiveness and, on multiview, the two distinct camera rows.
- Run the direct Pick/Home/Place example. Observe a red rejection and a green accepted center, then check the final skill result.
- Run the two empty-gripper **Move To** requests above. Compare the white start and cyan goal with the tool, inspect the path after settling, and repeat the goal for the single marker. Try a reachable target inside the post to check that a planning refusal clears the previous path.
- Close a viewer during use and confirm the skill can finish. Stop/Play and verify a fresh session with no old path or placement marker.

Each viewer uses a private socket and a bounded background sender with one packet in flight and one replaceable pending update. The display rate limits regular updates. A superseded plan can be cleared immediately. Camera previews are at most 320 pixels wide. Slow or dismissed windows can drop previews. Missing desktop libraries or a display produce a diagnostic in the launcher output.

SDK-free and headless geometry checks cover the numerical path, window handoff and scene geometry. Actual graphical alignment, workstation responsiveness and the interactive detour sequence require the desktop checks above.
