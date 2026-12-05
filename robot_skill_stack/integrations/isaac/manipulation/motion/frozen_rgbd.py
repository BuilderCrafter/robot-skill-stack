"""Adapt one selected mapping publication and the physical support floor to Lula."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure
from robot_skill_stack.world.spatial_mapping import MappingReadView, MappingService
from robot_skill_stack.world.spatial_mapping.frozen import MappingSourceError, select_mapping_publication
from .static_world import PlaneDomain, StaticObstacle, StaticWorldError, StaticWorldSnapshot, obstacle_from_primitive

if TYPE_CHECKING:
    from pxr import Usd
    from ..franka_backend import IsaacFrankaBackend


SUPPORT_PLANE_PATH = '/World/GroundPlane/CollisionPlane'


def capture_known_support(
    backend: IsaacFrankaBackend, *, stage: Usd.Stage | None = None,
) -> tuple[StaticObstacle, PlaneDomain, float]:
    """Read the named physical plane, its transform and stage units."""
    from pxr import Usd, UsdGeom, UsdPhysics
    if stage is None:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise StaticWorldError('Known support plane has no active USD stage')
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise StaticWorldError('Known support stage units must be positive and finite')
    robot_position = np.asarray(backend.robot.get_world_pose()[0], float) * meters_per_unit
    if robot_position.shape != (3,) or not np.isfinite(robot_position).all():
        raise StaticWorldError('Known support domain requires a finite robot base position')
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    path = SUPPORT_PLANE_PATH
    prim = stage.GetPrimAtPath(path)
    if (not prim or not prim.IsValid() or not prim.IsActive() or not prim.IsDefined()
            or prim.IsAbstract() or not prim.IsLoaded() or prim.GetPrimIndex().localErrors):
        raise StaticWorldError('Allowlisted support plane is unavailable: ' + path)
    if str(prim.GetTypeName()) != 'Plane' or not prim.HasAPI(UsdPhysics.CollisionAPI):
        raise StaticWorldError('Allowlisted support must be an actual Plane collider: ' + path)
    if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
        raise StaticWorldError('Allowlisted support plane collider is disabled: ' + path)
    ancestor = prim
    while ancestor and not ancestor.IsPseudoRoot():
        for attribute in ancestor.GetAttributes():
            if (attribute.GetName().startswith('xformOp:')
                    and attribute.ValueMightBeTimeVarying()):
                raise StaticWorldError('Known support transform is animated: ' + path)
        if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(ancestor)
            if (body.GetRigidBodyEnabledAttr().Get() is not False
                    and body.GetKinematicEnabledAttr().Get() is not True):
                raise StaticWorldError('Known support plane has a dynamic body: ' + path)
        ancestor = ancestor.GetParent()
    for attribute in prim.GetAttributes():
        if (attribute.GetName() in ('axis', 'physics:collisionEnabled')
                and attribute.ValueMightBeTimeVarying()):
            raise StaticWorldError('Known support geometry is animated: ' + path)
    # Transpose USD row vectors and convert the full affine map to meters.
    transform = np.asarray(xforms.GetLocalToWorldTransform(prim), float).T.copy()
    transform[:3] *= meters_per_unit
    obstacle, domain = obstacle_from_primitive(path, 'Plane', transform,
        axis=prim.GetAttribute('axis').Get() or 'Z', plane_center=robot_position)
    return obstacle, domain, meters_per_unit


def capture_mapping_world(
    backend: IsaacFrankaBackend, source: MappingService,
) -> tuple[StaticWorldSnapshot, MappingReadView]:
    """Freeze prepared boxes once and retain their original publication for evaluation."""
    try:
        view = select_mapping_publication(source)
    except MappingSourceError as error:
        raise PlanningFailure('planning_source_' + error.code, str(error)) from error
    boxes = view.obstacles.boxes
    if source.settings.obstacle_representation == 'reconstructed':
        from robot_skill_stack.world.spatial_mapping.reconstruction import combine
        try:
            boxes = combine(view)
        except ValueError as error:
            raise PlanningFailure('planning_source_reconstruction', str(error)) from error
    try:
        floor, domain, units = capture_known_support(backend)
    except Exception as error:
        raise PlanningFailure('planning_source_support', f'Cannot capture physical support: {error}') from error
    obstacles = tuple(StaticObstacle('/__mapping__/' + box.id, 'cuboid', box.center,
        orientation=box.orientation, dimensions=box.dimensions, approximation='mapped_cuboid') for box in boxes)
    return StaticWorldSnapshot((floor, *obstacles), view.timestamp, units, backend.robot.prim_path, (domain,)), view
