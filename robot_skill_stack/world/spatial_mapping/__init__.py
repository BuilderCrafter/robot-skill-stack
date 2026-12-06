"""Source-independent occupancy mapping, separate from semantic object state."""
from collections.abc import Callable

from .config import SpatialMappingConfig
from .occupancy import (
    GridSpec, OccupancyBatch, OccupancyMap, OccupancyQuery, OccupancySnapshot, OccupancyState,
)
from .obstacles import ObstacleBox, ObstacleExtractionSettings, ObstaclePacket
from .runtime import MappingInput, MappingReadView, MappingService

MappingSourceProvider = Callable[[], MappingService | None]

__all__ = ['MappingSourceProvider', 'SpatialMappingConfig', 'MappingService', 'MappingInput', 'MappingReadView',
           'GridSpec', 'OccupancyBatch', 'OccupancyMap', 'OccupancyQuery', 'OccupancySnapshot',
           'OccupancyState', 'ObstacleBox', 'ObstacleExtractionSettings', 'ObstaclePacket']
