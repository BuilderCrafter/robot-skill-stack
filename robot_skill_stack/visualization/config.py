"""Scene switches for the two desktop viewers."""

from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class CameraOptions:
    rgb: bool = True
    depth: bool = True
    segmentation: bool = True


@dataclass(frozen=True)
class PerceptionOptions:
    fused_cloud: bool = True
    object_clouds: bool = True
    fitted_primitives: bool = True


@dataclass(frozen=True)
class VisualizationConfig:
    enabled: bool = False
    update_hz: float = 2.0
    camera: CameraOptions = CameraOptions()
    perception: PerceptionOptions = PerceptionOptions()

    @classmethod
    def from_table(cls, table):
        if not isinstance(table, dict):
            raise ValueError('visualization must be a table')
        table = table.copy()
        config = cls(
            camera=CameraOptions(**table.pop('camera', {})),
            perception=PerceptionOptions(**table.pop('perception', {})),
            **table,
        )
        if type(config.enabled) is not bool:
            raise ValueError('visualization.enabled must be a boolean')
        if (
            type(config.update_hz) not in (int, float)
            or not math.isfinite(config.update_hz)
            or config.update_hz <= 0
        ):
            raise ValueError('visualization.update_hz must be finite and positive')
        for options in (config.camera, config.perception):
            if any(type(getattr(options, f.name)) is not bool for f in fields(options)):
                raise ValueError('Visualization channel switches must be booleans')
        return config

    def viewers(self, provider, has_mapping_cameras):
        if not self.enabled:
            return ()
        v1 = provider == 'perception'
        multiview = provider == 'multi_view'
        has_camera = v1 or multiview or has_mapping_cameras
        names = []
        if (has_camera and (self.camera.rgb or self.camera.depth)) or (v1 and self.camera.segmentation):
            names.append('camera')
        if (
            (v1 or multiview)
            and (self.perception.object_clouds or self.perception.fitted_primitives)
            or multiview
            and self.perception.fused_cloud
        ):
            names.append('perception')
        return tuple(names)
