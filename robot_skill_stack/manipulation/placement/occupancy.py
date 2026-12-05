"""Destination feasibility from one fixed-time occupancy publication."""
import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.world.model.entities import WorldObject
from robot_skill_stack.world.spatial_mapping import MappingSourceProvider, OccupancyState
from robot_skill_stack.world.spatial_mapping.frozen import MappingSourceError, check_occupancy_publication
from .types import PlacementFailureReason as Reason, PlacementResult


class OccupancyPlacementPlanner:
    def __init__(self, mapping_source_provider: MappingSourceProvider, *, clearance: float = .005):
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError('Placement clearance must be finite and nonnegative')
        self.mapping_source_provider = mapping_source_provider
        self.clearance = clearance

    def evaluate(self, obj: WorldObject, target: Pose) -> PlacementResult:
        source = self.mapping_source_provider()
        if source is None:
            return PlacementResult.failure(Reason.MAPPING_UNAVAILABLE, 'Mapping has not started.')
        view = source.snapshot()
        try:
            check_occupancy_publication(source, view)
        except MappingSourceError as exc:
            return PlacementResult.failure(Reason.MAPPING_UNAVAILABLE, str(exc),
                generation=view.generation, revision=view.revision, timestamp=view.timestamp)

        size = np.asarray(obj.size, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            return PlacementResult.failure(Reason.OBJECT_SIZE_UNKNOWN, 'Held object needs three positive dimensions.')
        if target.frame != 'world' or not np.isfinite(target.position).all():
            return PlacementResult.failure(Reason.INVALID_TARGET, 'Placement needs a finite world-frame center.')

        bottom = target.position[2] - size[2] / 2
        # The physical support is at world Z=0. Allow only numerical roundoff.
        if bottom < -1e-9:
            return PlacementResult.failure(Reason.INVALID_TARGET, 'Placement would penetrate the support floor.')
        lower = target.position - size / 2 - self.clearance
        upper = target.position + size / 2 + self.clearance
        lower[2] = max(0., lower[2])
        if np.any(upper <= lower):
            return PlacementResult.failure(Reason.INVALID_TARGET, 'Placement volume has no representable extent.')
        details = dict(generation=view.generation, revision=view.revision, timestamp=view.timestamp,
                       age_s=view.evaluated_at-view.timestamp, lower_m=lower.tolist(),
                       upper_m=upper.tolist(), clearance_m=self.clearance)
        spec = view.spec
        if np.any(lower < spec.bounds_min) or np.any(upper > spec.bounds_max):
            return PlacementResult.failure(Reason.OUT_OF_BOUNDS, 'Placement extends outside the mapped workspace.', **details)

        indices = spec.intersecting_indices(lower, upper)
        if not len(indices):
            return PlacementResult.failure(Reason.INVALID_TARGET, 'Placement volume has no resolvable cells.', **details)
        if source.settings.source == 'rgbd' and bottom <= 1e-9:
            # Measured support can occupy the cell containing Z=0. Keep every layer above it.
            floor_layer = spec.world_to_indices([*target.position[:2], 0.])[0, 2]
            indices = indices[indices[:, 2] != floor_layer]
        states = view.query_many(spec.indices_to_centers(indices)).states
        counts = np.bincount(states, minlength=len(OccupancyState))
        details.update(queried_voxels=len(states), free=int(counts[OccupancyState.FREE]),
                       occupied=int(counts[OccupancyState.OCCUPIED]), unknown=int(counts[OccupancyState.UNKNOWN]))
        if counts[OccupancyState.OUT_OF_BOUNDS]:
            return PlacementResult.failure(Reason.OUT_OF_BOUNDS, 'Placement query left the mapped workspace.', **details)
        if counts[OccupancyState.OCCUPIED]:
            return PlacementResult.failure(Reason.TARGET_OCCUPIED, 'Mapped occupancy intersects the placement volume.', **details)
        return PlacementResult.success(**details)
