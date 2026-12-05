"""Read the actual external colliders for the independent native acceptance veto."""
from itertools import product

import numpy as np

from tests.support.global_physical import PhysicalObstacle


def capture_physical_obstacles(stage, robot_prim_path):
    """Convert the acceptance fixtures' USD boxes and support plane to physical references."""
    from pxr import Usd, UsdGeom, UsdPhysics

    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not np.isfinite(units) or units <= 0.:
        raise ValueError('Invalid physical reference stage')
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    obstacles = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        path = str(prim.GetPath())
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        if path == robot_prim_path or path.startswith(robot_prim_path + '/'):
            continue
        if not prim.IsActive() or not prim.IsDefined() or prim.IsAbstract():
            continue
        if not prim.IsLoaded():
            raise ValueError(f'Unloaded external USD geometry: {path}')
        errors = prim.GetPrimIndex().localErrors
        if errors:
            raise ValueError(f'Unresolved external USD scene composition: {path}: {errors}')
        if not collision:
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            for attribute in ancestor.GetAttributes():
                if (attribute.GetName().startswith('xformOp:') and
                        attribute.ValueMightBeTimeVarying()):
                    raise ValueError(f'Animated external collider transform is not static: {path}')
            if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                body = UsdPhysics.RigidBodyAPI(ancestor)
                if (body.GetRigidBodyEnabledAttr().Get() is not False and
                        body.GetKinematicEnabledAttr().Get() is not True):
                    raise ValueError(f'Dynamic external body is not a static planning obstacle: {path}')
            ancestor = ancestor.GetParent()
        for attribute in prim.GetAttributes():
            if (attribute.GetName() in ('size', 'axis', 'physics:collisionEnabled') and
                    attribute.ValueMightBeTimeVarying()):
                raise ValueError(f'Animated external collision geometry is not static: {path}')
        matrix = np.asarray(xforms.GetLocalToWorldTransform(prim), float).T
        linear, origin = matrix[:3, :3] * units, matrix[:3, 3] * units
        kind = str(prim.GetTypeName())
        if kind == 'Cube':
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            corners = np.array(list(product((-half, half), repeat=3)))
            obstacles.append(PhysicalObstacle.convex(path, corners @ linear.T + origin))
        elif kind == 'Plane' and path == '/World/GroundPlane/CollisionPlane':
            axis = str(prim.GetAttribute('axis').Get() or 'Z')
            normal = np.linalg.solve(linear.T, np.eye(3)['XYZ'.index(axis)])
            obstacles.append(PhysicalObstacle.plane(path, origin, normal))
        else:
            raise ValueError(f'Unsupported physical reference collider {kind}: {path}')
    if not any(item.known_support for item in obstacles):
        raise ValueError('Physical reference floor is missing')
    return tuple(obstacles)
