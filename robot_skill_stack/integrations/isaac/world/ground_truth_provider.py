from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import omni.usd
from pxr import Usd, UsdGeom

from robot_skill_stack.common.types import Pose
from robot_skill_stack.world.model.observations import ObjectObservation
from robot_skill_stack.world.model.provider import ObservationBatch
from robot_skill_stack.world.model.primitives import PrimitiveGeometry, PrimitiveShape

if TYPE_CHECKING:
    from robot_skill_stack.integrations.isaac.config import ObjectConfig
    from robot_skill_stack.world.model.context import ObservationContext


class IsaacGroundTruthProvider:
    """Publish current active USD children without owning cameras or subscriptions."""

    def __init__(self, objects_root: str, object_configs: dict[str, ObjectConfig] | None = None) -> None:
        self.objects_root = objects_root
        self.object_configs = object_configs or {}
        self.bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_],
            useExtentsHint=True,
        )

    def _objects(self) -> list[Usd.Prim]:
        """Enumerate live children on each sample instead of caching scene identities."""
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(self.objects_root)

        if not root.IsValid():
            raise RuntimeError(f"Objects root not found: {self.objects_root}")

        return [
            prim
            for prim in root.GetChildren()
            if prim.IsValid() and prim.IsActive()
        ]

    @staticmethod
    def _object_id(prim: Usd.Prim) -> str:
        custom = prim.GetCustomData()
        return str(custom.get("object_id", prim.GetName())).lower()

    @staticmethod
    def _shape_prim(prim: Usd.Prim) -> Usd.Prim | None:
        if not prim.IsA(UsdGeom.Xform):
            return prim
        shapes = (child for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                  if child.IsA(UsdGeom.Gprim))
        first = next(shapes, None)
        return first if next(shapes, None) is None else None

    @staticmethod
    def _class_name(prim: Usd.Prim, shape: Usd.Prim | None) -> str:
        custom = prim.GetCustomData()
        if "class_name" in custom:
            return str(custom["class_name"])
        if shape is not None:
            for schema, name in ((UsdGeom.Cube, "cube"), (UsdGeom.Sphere, "sphere"), (UsdGeom.Cylinder, "cylinder")):
                if shape.IsA(schema):
                    return name
        return "unknown"

    @staticmethod
    def _pose(transform, meters_per_unit: float) -> Pose:
        # ExtractRotationQuat expects a rotation matrix. Normalizing its result
        # after feeding it scale gives the wrong angle even for uniform scale.
        rotation = transform.RemoveScaleShear().ExtractRotationQuat()
        return Pose(np.asarray(transform.ExtractTranslation()) * meters_per_unit,
                    [rotation.GetReal(), *rotation.GetImaginary()], frame="world")

    def _local_dimensions(self, source, scale, meters_per_unit, override):
        """Read physical diameters in the geometric prim's XYZ frame."""
        axis = 2
        cylinder = UsdGeom.Cylinder(source) if source.IsA(UsdGeom.Cylinder) else None
        if cylinder is not None:
            axis = ("X", "Y", "Z").index(cylinder.GetAxisAttr().Get())
        if override is not None:
            return override.copy(), axis  # Already physical metres, including scale.
        if source.IsA(UsdGeom.Cube):
            local = np.full(3, UsdGeom.Cube(source).GetSizeAttr().Get())
        elif source.IsA(UsdGeom.Sphere):
            local = np.full(3, 2 * UsdGeom.Sphere(source).GetRadiusAttr().Get())
        elif cylinder is not None:
            local = np.full(3, 2 * cylinder.GetRadiusAttr().Get())
            local[axis] = cylinder.GetHeightAttr().Get()
        else:
            # Only explicitly classified meshes or compounds enter this fallback.
            bounds = self.bbox_cache.ComputeUntransformedBound(source).ComputeAlignedRange()
            local = np.asarray(bounds.GetSize())
        return local * scale * meters_per_unit, axis

    def _measure(self, source, name, transform, meters_per_unit, override):
        """Return world AABB dimensions and a grasp primitive in its own axes."""
        unknown = PrimitiveGeometry(PrimitiveShape.UNKNOWN)
        # USD row i maps the i-th local unit vector into world coordinates.
        linear = np.asarray(transform, dtype=float)[:3, :3]
        scale = np.linalg.norm(linear, axis=1)
        axes = np.divide(linear, scale[:, None], out=np.zeros_like(linear), where=scale[:, None] > 0)
        if name not in ("cube", "box", "sphere", "cylinder"):
            if override is not None:
                return np.abs(axes).T @ override, unknown
            bounds = self.bbox_cache.ComputeWorldBound(source).ComputeAlignedRange()
            size = np.asarray(bounds.GetSize()) * meters_per_unit
            return (size if np.isfinite(size).all() else None), unknown
        orthogonal = np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0)
        dims, axis = self._local_dimensions(source, scale, meters_per_unit, override)
        if not np.isfinite(dims).all() or np.any(dims <= 0):
            return None, unknown
        # Each row is one physical diameter/edge expressed in world coordinates.
        edges = dims[:, None] * axes
        geometry = unknown
        if name in ("cube", "box"):
            world_size = np.abs(edges).sum(axis=0)
            if orthogonal:
                # A quarter-turn exchanges the two axes of a rectangular footprint.
                quarter, yaw = divmod(np.arctan2(axes[0, 1], axes[0, 0]), np.pi / 2)
                if np.pi / 2 - yaw < 1e-12:  # USD can return an exact quarter-turn one ULP below the boundary.
                    quarter, yaw = quarter + 1, 0.
                box_size = dims[[1, 0, 2]] if int(quarter) % 2 else dims
                geometry = PrimitiveGeometry(PrimitiveShape.CUBE, 1., box_size=box_size, yaw=float(yaw))
        elif name == "sphere":
            world_size = np.linalg.norm(edges, axis=0)
            if orthogonal and np.allclose(dims, dims[0], rtol=1e-6, atol=0):
                geometry = PrimitiveGeometry(PrimitiveShape.SPHERE, 1., radius=float(dims[0] / 2))
        else:
            radial = [i for i in range(3) if i != axis]
            world_size = np.abs(edges[axis]) + np.linalg.norm(edges[radial], axis=0)
            if orthogonal and np.isclose(dims[radial[0]], dims[radial[1]], rtol=1e-6, atol=0):
                geometry = PrimitiveGeometry(PrimitiveShape.CYLINDER, 1., axis=axes[axis],
                                             radius=float(dims[radial[0]] / 2), length=float(dims[axis]))
        return world_size, geometry

    @staticmethod
    def _graspable(prim: Usd.Prim, cfg: ObjectConfig | None) -> bool:
        if cfg is not None:
            return cfg.graspable
        return bool(prim.GetCustomData().get("graspable", True))

    def observe(self, context: ObservationContext | None = None) -> ObservationBatch:
        observations = []
        self.bbox_cache.Clear()

        for prim in self._objects():
            object_id = self._object_id(prim)
            cfg = self.object_configs.get(object_id)

            shape = self._shape_prim(prim)
            class_name = self._class_name(prim, shape)
            source = prim if shape is None else shape
            transform = UsdGeom.Xformable(source).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            meters_per_unit = UsdGeom.GetStageMetersPerUnit(prim.GetStage())
            pose = self._pose(transform, meters_per_unit)
            size, geometry = self._measure(source, class_name.lower(), transform, meters_per_unit,
                                           cfg.size if cfg is not None else None)
            observations.append(
                ObjectObservation(
                    object_id=object_id,
                    class_name=class_name,
                    pose=pose,
                    size=size,
                    geometry=geometry,
                    graspable=self._graspable(prim, cfg),
                    visible=True,
                    confidence=1.0,
                    source="ground_truth",
                    metadata={
                        "prim_path": prim.GetPath().pathString,
                    },
                )
            )

        return ObservationBatch(observations, time.monotonic())

    def forget(self, object_id: str) -> None:
        pass  # Ground truth enumerates live scene objects on every sample.

    def close(self) -> None:
        pass  # This adapter owns no camera or subscriptions.
