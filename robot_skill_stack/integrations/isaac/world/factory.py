"""Initialize the configured semantic source and its camera resources."""
from __future__ import annotations

import omni.kit.app

from robot_skill_stack.integrations.isaac.config import SceneConfig
from robot_skill_stack.integrations.isaac.runtime_lifecycle import warm_cameras
from robot_skill_stack.integrations.isaac.sensors.rgbd_camera import IsaacRgbdCamera
from robot_skill_stack.integrations.isaac.world.ground_truth_provider import IsaacGroundTruthProvider
from robot_skill_stack.world.model.provider import WorldObservationProvider
from robot_skill_stack.world.perception import build_perception_provider


async def create_source(config: SceneConfig) -> WorldObservationProvider:
    """Initialize the selected source; transfer camera ownership after warm-up succeeds."""
    kind = config.world.provider
    if kind == 'ground_truth':
        return IsaacGroundTruthProvider(config.ground_truth.objects_root, config.ground_truth.objects)
    if kind == 'multi_view':
        from robot_skill_stack.integrations.isaac.world.multiview import create_cameras
        settings = config.multi_view
        source = create_cameras(settings.camera_prim_paths, settings.resolution, max_skew=settings.max_skew)
    elif kind == 'perception':
        settings = None
        source = IsaacRgbdCamera(config.perception.camera_prim_path, resolution=config.perception.resolution)
    else:
        raise ValueError(f'Unsupported observation source: {kind}')
    try:
        if kind == 'perception':
            source.initialize(semantic_segmentation=False)
        await warm_cameras(omni.kit.app.get_app())
        return build_perception_provider(kind, source, scene=config.scene, settings=settings)
    except BaseException as exc:
        try:
            source.close()
        except Exception as cleanup:
            exc.add_note(f'Camera cleanup also failed: {cleanup}')
        raise
