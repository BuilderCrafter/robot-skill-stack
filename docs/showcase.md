# Camera and perception showcase

On the `showcase` branch, run this command once from the repository root in the university Ubuntu desktop session. It requires a desktop Python 3.11 with `venv` support and the system OpenGL and OpenMP runtime libraries. The installer can also find an existing Python 3.11 through `uv`. To select an interpreter explicitly, set `SHOWCASE_PYTHON` to its path. The installer places NumPy 1.26.4, desktop OpenCV and CPU Open3D under `.venv/showcase`. [Version pins](../requirements-showcase.txt)

```bash
./scripts/install_showcase_viewers.sh
```

Launch Isaac with `./run_isaac_sim.sh`, open the matching stage, select **Scene Profile** and press **Initialize Runtime**. With the timeline playing, each window opens when it has its first displayable data. Both windows use the current desktop and can be viewed through AnyDesk.

| Demo | Stage and profile | What to look for |
|---|---|---|
| V1 | [Playground](../scenes/playground.usd) · [Showcase V1](../config/scenes/showcase_v1.toml) | Compare a colored mask with the corresponding measured 3D points and fitted wireframe. |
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
```

Ground-truth semantics with RGB-D mapping can display the mapping cameras' images. With ground truth for both sources there are no viewer windows. A shared camera appears once. Mapping cameras with distinct paths appear in their own rows.

## Reading the displays

- Each camera row names its camera and shows the latest available enabled channels. Depth uses a fixed 0.2–2.0 m scale. Near is purple, far is yellow, positive values outside the range saturate, and invalid returns are black.
- V1 masks come from accepted discovery results. RGB/depth and masks each carry their original monotonic acquisition time in seconds. A slower semantic result can describe an earlier exposure than the adjacent live image.
- Object points and their fits are in world coordinates. Colors identify candidates within a result and can change between results. A matching wireframe shows the estimated box, sphere or cylinder. Unknown shapes show their measured points only. Multiview fits with unverified shape parameters have a gray wireframe. Its fused measurements are dark gray and carry no per-point camera attribution.
- In the 3D window, drag to rotate, scroll to zoom, and Ctrl-drag to pan. Close either window to dismiss it for the current run. Stop/Play or reinitializing the runtime starts a fresh viewer session. [Open3D controls](https://www.open3d.org/docs/release/tutorial/visualization/visualization.html)

## Runtime and verification

Each viewer has its own process and private local socket. A background sender prepares display packets with at most one in flight and one replaceable pending update. The configured rate caps display updates. Camera previews are downsampled to at most 320 pixels wide. The multiview worker can return its existing fused points on sampled results. A stalled or closed viewer can drop previews while robotics processing continues. Missing viewer packages or an unavailable display generate a diagnostic in the launcher output.

Brev checks cover the numerical data path, bounded handoff and process shutdown headlessly. On the workstation, verify camera labels and mask colors, alignment of wireframes with measurements, mouse navigation across updates, and window dismissal and Stop/Play during an ordinary run. Live responsiveness depends on the workstation and scene.

For a subsequent mapping view, use the mapping service's published map and obstacle representation with their acquisition time and generation. Mapping and semantics have independent sources and publication schedules.
