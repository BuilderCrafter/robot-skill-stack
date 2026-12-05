# Semantic perception

Both depth-based providers discover tabletop primitives and publish `ObjectObservation` records in
the world frame. A record carries a persistent ID, pose, size, class when known, and measured
primitive geometry. Skills and the GUI read the resulting WorldModel. The independent ground-truth
provider can publish the same contract from authored objects.
[Observation types](../robot_skill_stack/world/model/observations.py)

| `world.provider` | Input | Best supported use |
|---|---|---|
| `perception` (V1) | One fixed RGB-D camera | Separated, support-plane objects in the playground. This is the default cube manipulation setup. |
| `multi_view` | One or more distinct calibrated cameras | Multiple viewpoints of boxes, spheres and upright or lying cylinders. The demonstration uses two 640×480 views. |
| `ground_truth` | Configured USD object root and optional overrides | Known scene identities and poses for reference or controlled manipulation. |

## From depth to geometry

The geometric input is image-plane depth in meters, pinhole intrinsics and a camera-to-world
transform. Camera coordinates point right, down and forward. Back-projection scales the calibrated
pixel direction by depth, then transforms the point into the world frame. V1 uses its integer pixel
coordinates. Multiview projects at half-pixel centers. Both crop to the scene workspace and remove
the support plane. RGB-D detection uses measured surfaces without fixture IDs or authored object
dimensions.

**V1.** The discoverer groups eight-connected foreground pixels that are also near each other in 3D.
Each component supplies an image mask and a set of world-space points for fitting. Size, compactness
and proximity to the support plane constrain which candidates can become tracks. The primitive
estimator fits box, sphere and cylinder models and can return unknown for ambiguous geometry. The
provider can recover a visible object's mask or cloud on request. Only the object estimate goes into
the persistent model. [V1 implementation](../robot_skill_stack/world/perception/v1)

**Multiview.** Each configured camera must supply a distinct exposure within the allowed time skew.
The processor subsamples depth, crops the points and voxelizes each view before fusing and
voxelizing the combined cloud. Coarse 3D clusters are refined using metric connectivity. Competing
primitive fits can explain a component as one solid or separate sufficiently supported objects.
Overlapping or unresolved components can remain unknown. The default profile uses stride 2 and 2 mm
voxels, with a 12,000-point fused-cloud limit.
[Processor](../robot_skill_stack/world/perception/multiview/provider.py) ·
[Segmentation](../robot_skill_stack/world/perception/multiview/segmentation.py)

**Geometry qualification.** A shape label alone does not establish grasp dimensions. Multiview
checks surface coverage, agreement between views and measured extents. For yaw-aligned boxes,
projected depth transitions and visible side planes constrain the horizontal edges. Top and low-side
samples constrain height relative to the support. Cylinders require curvature and evidence for the
relevant caps or endpoints. A recognized shape can remain ungraspable when a bound is hidden. Fit
confidence is a model score.
[Primitive fitting](../robot_skill_stack/world/perception/multiview/fitting.py) ·
[Box qualification](../robot_skill_stack/world/perception/multiview/observability.py)

## Identity, freshness and limits

Both trackers confirm a new ID after three consecutive detections and use one-to-one association.
Held IDs are protected. A short-lived placement hint helps reacquire an object after transport while
its measured pose continues to come from observations. The updater admits increasing, fresh
timestamps for the current context. An empty fresh batch and the absence of a new exposure have
different meanings. Missing or stale objects lose visibility, and unprotected records expire after
the configured retention period (15 s by default).
[WorldModel updater](../robot_skill_stack/world/model/updater.py)

The one-second semantic freshness limit matters during motion. In the retained two-camera check, all
four objects had accurate static geometry, yet the large sphere disappeared from the WorldModel's
visible set between publications. One camera is supported, but a gripper can hide the only view of
an edge or object. Touching or stacked objects, arbitrary orientations and crossing similar objects
remain difficult. Semantic detection has no general robot-return filter. Full multiview Pick/Place
remains unvalidated. [Native acceptance](validation.md) ·
[Historical viewpoint comparisons](history.md)
