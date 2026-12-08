from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
import math
import tomllib
import numpy as np

from robot_skill_stack.world.spatial_mapping import SpatialMappingConfig
from robot_skill_stack.world.perception.config import PerceptionConfig, MultiViewConfig
from robot_skill_stack.visualization.config import VisualizationConfig


@dataclass(frozen=True)
class RobotConfig:
    backend: str
    prim_path: str


@dataclass(frozen=True)
class WorldConfig:
    provider: str
    update_hz: float | None = None
    stale_object_ttl: float = 15.0

    def __post_init__(self):
        for value in (self.update_hz, self.stale_object_ttl):
            if value is not None and (type(value) not in (int, float) or
                                      not math.isfinite(value) or value <= 0):
                raise ValueError('update_hz and stale_object_ttl must be finite and > 0')


@dataclass(frozen=True)
class SceneGeometry:
    support_plane_z: float
    workspace_min: np.ndarray
    workspace_max: np.ndarray

    def __post_init__(self):
        for name in ('workspace_min', 'workspace_max'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f'{name} must contain three finite values')
            object.__setattr__(self, name, value)
        if not math.isfinite(self.support_plane_z) or np.any(self.workspace_min >= self.workspace_max):
            raise ValueError('Scene requires a finite support plane and increasing workspace bounds')


@dataclass(frozen=True)
class ObjectConfig:
    prim_path: str
    size: np.ndarray | None = None
    graspable: bool = True

    def __post_init__(self):
        if self.size is not None:
            size = np.asarray(self.size, dtype=float)
            if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
                raise ValueError('Object size must contain three finite positive values')
            object.__setattr__(self, 'size', size)


@dataclass(frozen=True)
class GroundTruthConfig:
    objects_root: str | None = None
    objects: dict[str, ObjectConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class MotionConfig:
    strategy: str = 'direct'
    rrt_seed: int = 123456
    rrt_max_iterations: int = 10000

    def __post_init__(self):
        if not isinstance(self.strategy, str):
            raise ValueError('motion.strategy must be a string')
        if self.strategy == 'hybrid':
            raise ValueError(f'Unsupported motion strategy {self.strategy!r}: '
                             'not implemented; select \'direct\'')
        if self.strategy not in ('direct', 'global'):
            raise ValueError(f'Unknown motion strategy {self.strategy!r}; '
                             'supported strategies: direct, global')
        if type(self.rrt_seed) is not int or not 1 <= self.rrt_seed <= 2**31-1:
            raise ValueError('motion.rrt_seed must be an integer between 1 and 2147483647')
        if type(self.rrt_max_iterations) is not int or not 1 <= self.rrt_max_iterations <= 50000:
            raise ValueError('motion.rrt_max_iterations must be an integer between 1 and 50000')


@dataclass(frozen=True)
class SceneConfig:
    robot: RobotConfig
    world: WorldConfig
    scene: SceneGeometry
    perception: PerceptionConfig
    ground_truth: GroundTruthConfig
    multi_view: MultiViewConfig = field(default_factory=MultiViewConfig)
    spatial_mapping: SpatialMappingConfig = field(default_factory=SpatialMappingConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    def __post_init__(self):
        if (self.motion.strategy == 'global' and self.spatial_mapping.source == 'rgbd'
                and not self.spatial_mapping.automatic_robot_filter):
            raise ValueError('RGB-D global motion requires automatic robot self-filtering')

    @cached_property
    def semantic_camera_paths(self) -> tuple[str, ...]:
        if self.world.provider == 'perception':
            return (self.perception.camera_prim_path,)
        if self.world.provider == 'multi_view':
            return self.multi_view.camera_prim_paths
        return ()

    @cached_property
    def mapping_settings(self) -> SpatialMappingConfig:
        """Resolve omitted RGB-D cameras and the configured robot exclusion once per scene."""
        settings = self.spatial_mapping
        if settings.source == 'rgbd' and not settings.camera_prim_paths:
            if not self.semantic_camera_paths:
                raise ValueError('RGB-D mapping with ground-truth semantics requires camera_prim_paths')
            return replace(settings, camera_prim_paths=self.semantic_camera_paths)
        if (settings.source == 'ground_truth'
                and self.robot.prim_path not in settings.excluded_prim_paths):
            return replace(settings, excluded_prim_paths=(*settings.excluded_prim_paths, self.robot.prim_path))
        return settings

    @property
    def required_prims(self) -> tuple[str, ...]:
        paths = [self.robot.prim_path, *self.semantic_camera_paths]
        if self.world.provider == 'ground_truth':
            paths.append(self.ground_truth.objects_root)
            paths.extend(obj.prim_path for obj in self.ground_truth.objects.values())
        settings = self.mapping_settings
        if settings.source == 'rgbd':
            paths.extend(settings.camera_prim_paths)
        return tuple(paths)


def load_scene_config(path: str | Path) -> SceneConfig:
    with Path(path).open('rb') as stream:
        data = tomllib.load(stream)
    unknown = set(data)-{'robot', 'world', 'scene', 'perception', 'ground_truth',
                        'multi_view', 'spatial_mapping', 'motion', 'visualization'}
    if unknown:
        raise ValueError(f'Unsupported configuration sections: {sorted(unknown)}')
    try:
        ground_truth = dict(data.get('ground_truth', {}))
        objects = {name: ObjectConfig(**cfg) for name, cfg in ground_truth.pop('objects', {}).items()}
        config = SceneConfig(
            RobotConfig(**data['robot']), WorldConfig(**data['world']),
            SceneGeometry(**data['scene']), PerceptionConfig(**data.get('perception', {})),
            GroundTruthConfig(objects=objects, **ground_truth),
            MultiViewConfig(**data.get('multi_view', {})),
            SpatialMappingConfig(**data.get('spatial_mapping', {})),
            MotionConfig(**data.get('motion', {})),
            VisualizationConfig.from_table(data.get('visualization', {})),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f'Invalid scene configuration: {exc}') from exc
    if config.robot.backend != 'franka':
        raise ValueError(f'Unsupported robot backend: {config.robot.backend}')
    if config.world.provider not in ('perception', 'ground_truth', 'multi_view'):
        raise ValueError(f'Unsupported observation source: {config.world.provider}')
    if config.world.provider == 'multi_view' and not config.semantic_camera_paths:
        raise ValueError('multi_view requires at least one camera prim path')
    if any(not isinstance(p, str) or not p.startswith('/') for p in config.required_prims):
        raise ValueError('Selected robot/source requires absolute simulator prim paths')
    return config
