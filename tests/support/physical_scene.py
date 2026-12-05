"""Exact USD collider capture for the independent native acceptance veto."""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from robot_skill_stack.integrations.isaac.manipulation.motion.static_world import (
    StaticObstacle, StaticWorldError, StaticWorldSnapshot, _affine, _quaternion, obstacle_from_primitive,
)

if TYPE_CHECKING:
    from pxr import Usd


def box_from_convex_hull_points(path: str, points: ArrayLike, transform: ArrayLike) -> StaticObstacle:
    """Exact box recognition for a convex-hull mesh, never an AABB fallback."""
    vertices = np.asarray(points, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices) or not np.isfinite(vertices).all():
        raise StaticWorldError(f'Invalid physical convex-hull vertices: {path}')
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if np.any(high <= low):
        raise StaticWorldError(f'Degenerate physical convex hull: {path}')
    # Exact corner membership avoids silently enclosing slightly non-box data.
    if not np.all((vertices == low) | (vertices == high)):
        raise StaticWorldError(f'Convex-hull mesh is not an exact cuboid: {path}')
    corners = {tuple(row) for row in (vertices == high).astype(int)}
    if len(corners) != 8:
        raise StaticWorldError(f'Convex-hull mesh does not contain all eight box corners: {path}')
    matrix, rotation, scales = _affine(transform)
    center = matrix[:3, :3]@((low+high)/2)+matrix[:3, 3]
    return StaticObstacle(path, 'cuboid', tuple(center), _quaternion(rotation),
        dimensions=tuple((high-low)*scales), source_kind='Mesh:convexHull_exact_box')


def capture_static_world(stage: Usd.Stage, robot_prim_path: str = '/Franka', *,
                         timestamp: float | None = None) -> StaticWorldSnapshot:
    """Read all enabled external colliders once on the USD owner thread.

    Dynamic nonkinematic actors are unsupported even when momentarily at rest.
    Kinematic/static actors are frozen under the caller's stationarity contract.
    Visibility/purpose never removes an enabled physical collider.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    if (not isinstance(robot_prim_path, str) or not robot_prim_path.startswith('/') or
            robot_prim_path == '/'):
        raise StaticWorldError('Robot exclusion must be an absolute subtree below the stage root')
    robot_prim_path = robot_prim_path.rstrip('/')
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise StaticWorldError('USD metersPerUnit must be finite and positive')
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    robot = stage.GetPrimAtPath(robot_prim_path)
    if not robot or not robot.IsValid():
        raise StaticWorldError(f'Robot subtree is missing: {robot_prim_path}')
    robot_position = np.asarray(xforms.GetLocalToWorldTransform(robot), dtype=float).T[:3, 3] * meters_per_unit
    obstacles, domains = [], []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        path = str(prim.GetPath())
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        if path == robot_prim_path or path.startswith(robot_prim_path + '/'):
            continue
        if not prim.IsActive() or not prim.IsDefined() or prim.IsAbstract():
            continue
        if not prim.IsLoaded():
            raise StaticWorldError(f'Unloaded external USD geometry: {path}')
        errors = prim.GetPrimIndex().localErrors
        if errors:
            raise StaticWorldError(f'Unresolved external USD scene composition: {path}: {errors}')
        if not collision:
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            for attribute in ancestor.GetAttributes():
                if (attribute.GetName().startswith('xformOp:') and
                        attribute.ValueMightBeTimeVarying()):
                    raise StaticWorldError(f'Animated external collider transform is not static: {path}')
            if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                body = UsdPhysics.RigidBodyAPI(ancestor)
                if (body.GetRigidBodyEnabledAttr().Get() is not False and
                        body.GetKinematicEnabledAttr().Get() is not True):
                    raise StaticWorldError(f'Dynamic external body is not a static planning obstacle: {path}')
            ancestor = ancestor.GetParent()
        for attribute in prim.GetAttributes():
            if (attribute.GetName() in ('points', 'size', 'radius', 'height', 'axis',
                    'physics:collisionEnabled', 'physics:approximation') and
                    attribute.ValueMightBeTimeVarying()):
                raise StaticWorldError(f'Animated external collision geometry is not static: {path}')
        # USD row vectors become a column-vector affine map, with scale in meters.
        transform = np.asarray(xforms.GetLocalToWorldTransform(prim), dtype=float).T.copy()
        transform[:3] *= meters_per_unit
        kind = str(prim.GetTypeName())
        if prim.IsA(UsdGeom.Mesh):
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approximation != 'convexHull':
                raise StaticWorldError(f'Unsupported physical mesh collision approximation {approximation}: {path}')
            mesh = UsdGeom.Mesh(prim)
            if mesh.GetHoleIndicesAttr().Get():
                raise StaticWorldError(f'Physical mesh with holes is unsupported: {path}')
            obstacles.append(box_from_convex_hull_points(path, mesh.GetPointsAttr().Get(), transform))
            continue
        params = {}
        if kind == 'Cube':
            params['size'] = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        elif kind == 'Sphere':
            params['radius'] = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        elif kind == 'Capsule':
            shape = UsdGeom.Capsule(prim)
            params.update(radius=float(shape.GetRadiusAttr().Get()), height=float(shape.GetHeightAttr().Get()),
                axis=str(shape.GetAxisAttr().Get()))
        elif kind == 'Plane':
            params.update(axis=str(prim.GetAttribute('axis').Get() or 'Z'), plane_center=robot_position)
        descriptor, domain = obstacle_from_primitive(path, kind, transform, **params)
        obstacles.append(descriptor)
        if domain is not None:
            domains.append(domain)
    return StaticWorldSnapshot(tuple(sorted(obstacles, key=lambda item: item.path)),
        time.monotonic() if timestamp is None else float(timestamp), meters_per_unit, robot_prim_path,
        plane_domains=tuple(domains))
