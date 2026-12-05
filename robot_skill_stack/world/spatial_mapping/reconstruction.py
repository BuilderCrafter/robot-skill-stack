"""Optional measured boxes and conservative assembly with observed cuboids."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from . import box_geometry
from .obstacles import ObstacleBox
from .runtime import MappingInput, MappingReadView


@dataclass(frozen=True)
class InferredGeometry:
    """Qualified geometry, or a refusal reason; identity belongs to the map view."""
    models: tuple[Mapping[str, object], ...] = ()
    reason: str | None = None


def infer(payload: MappingInput, scene) -> InferredGeometry:
    """Qualify measured candidates using the exposure-matched robot observations."""
    return InferredGeometry(*box_geometry.reconstruct(payload.frames, scene, payload.robot_snapshots))


def combine(view: MappingReadView) -> list[ObstacleBox]:
    """Replace only fully contained, nonfloor cuboids with qualified boxes."""
    product = view.inferred
    if product is None:
        raise ValueError('No inferred geometry accompanies this occupancy publication')
    if product.reason is not None:
        raise ValueError('Reconstruction: ' + product.reason)
    models = product.models
    boxes = []
    for i, model in enumerate(models):
        yaw = model['yaw_rad']
        boxes.append(ObstacleBox(f'inferred:{view.generation}:{view.revision}:{i}',
            tuple(model['center']), tuple(model['dimensions']), view.timestamp + view.evidence_ttl,
            (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))))
    floor_top = view.obstacles.support_plane_z + view.spec.voxel_size + 1e-12
    for box in view.obstacles.boxes:
        if box.center[2] + box.dimensions[2] / 2 > floor_top:
            corners = np.asarray(box.center) + box_geometry.CORNERS * np.asarray(box.dimensions)
            if any(np.all(abs((corners - model['center']) @ model['rotation']) + 1e-12 <= model['dimensions'] / 2)
                   for model in models):
                continue
        boxes.append(box)
    if len(boxes) > 64:
        raise ValueError('Combined inferred/observed world exceeds 64 camera proxies')
    return boxes
