"""Mapping settings, independent of the semantic observation provider."""
from dataclasses import dataclass
import math

from robot_skill_stack.world.spatial_mapping.occupancy import GridSpec


@dataclass(frozen=True)
class SpatialMappingConfig:
    """Configuration for RGB-D or USD ground-truth mapping.

    Bounds and voxel size define the shared occupancy grid; camera and robot
    filtering parameters apply to the RGB-D source only.
    """
    source: str = 'ground_truth'
    bounds_min: tuple[float, float, float] = (.10, -.45, -.05)
    bounds_max: tuple[float, float, float] = (.85, .45, .65)
    voxel_size: float = .01
    max_voxels: int = 2_000_000
    camera_prim_paths: tuple[str, ...] = ()
    stride: int = 8
    max_rays: int = 1024
    max_voxel_visits: int = 500_000
    max_depth: float = 5.
    max_skew: float = .025
    max_frame_age: float = 1.
    stale_after: float = 1.
    evidence_ttl: float = 5.
    update_hz: float | None = None
    excluded_prim_paths: tuple[str, ...] = ('/Franka',)
    max_candidate_voxels: int = 8_000_000
    automatic_robot_filter: bool = False
    robot_depth_tolerance: float = .005
    robot_pose_tolerance: float = .01
    max_obstacles: int = 64
    obstacle_representation: str = 'occupied'
    extract_obstacles: bool = False

    def __post_init__(self) -> None:
        """Normalize grid bounds and validate sampling and freshness limits."""
        if self.source not in ('ground_truth', 'rgbd'):
            raise ValueError('spatial_mapping source must be ground_truth or rgbd')
        if type(self.automatic_robot_filter) is not bool:
            raise ValueError('spatial_mapping automatic_robot_filter must be true/false')
        if type(self.extract_obstacles) is not bool:
            raise ValueError('spatial_mapping.extract_obstacles must be true/false')
        if type(self.max_obstacles) is not int or not 1 <= self.max_obstacles <= 128:
            raise ValueError('spatial_mapping.max_obstacles must be an integer between 1 and 128')
        if self.obstacle_representation not in ('occupied', 'reconstructed'):
            raise ValueError('spatial_mapping.obstacle_representation must be occupied or reconstructed')
        if self.obstacle_representation == 'reconstructed' and (self.source != 'rgbd' or self.max_obstacles != 64):
            raise ValueError('Reconstructed boxes require RGB-D and a 64-obstacle budget')
        grid_spec = self.grid_spec()
        object.__setattr__(self, 'bounds_min', tuple(grid_spec.bounds_min))
        object.__setattr__(self, 'bounds_max', tuple(grid_spec.bounds_max))
        for name in ('stride', 'max_rays', 'max_voxel_visits', 'max_candidate_voxels'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'spatial_mapping {name} must be a positive integer')
        for name in ('max_depth', 'max_skew', 'max_frame_age', 'stale_after', 'evidence_ttl',
                     'update_hz', 'robot_depth_tolerance', 'robot_pose_tolerance'):
            value = getattr(self, name)
            if value is None and name == 'update_hz':
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'spatial_mapping {name} must be finite and positive')
        for name in ('camera_prim_paths', 'excluded_prim_paths'):
            values = tuple(getattr(self, name))
            if (any(not isinstance(path, str) or not path.startswith('/') or
                    any(not part.isidentifier() for part in path[1:].split('/')) for path in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f'spatial_mapping {name} requires distinct absolute prim paths')
            object.__setattr__(self, name, values)

    def grid_spec(self) -> GridSpec:
        """Produce the SDK-independent occupancy grid specification."""
        return GridSpec(self.bounds_min, self.bounds_max, self.voxel_size, self.max_voxels)
