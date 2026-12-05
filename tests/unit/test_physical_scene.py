"""Independent physical reference capture for the native box and floor fixtures."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.support.physical_scene import capture_physical_obstacles


class Attr:
    def __init__(self, value):
        self.value = value

    def Get(self, *unused):
        return self.value


class Prim:
    def __init__(self, path, kind='Cube', *, collision=True, enabled=True,
                 parent=None, dynamic=False, kinematic=False, loaded=True, errors=(), transform=None):
        self.path, self.kind = path, kind
        self.collision, self.enabled, self.parent = collision, enabled, parent
        self.dynamic, self.kinematic, self.loaded, self.errors = dynamic, kinematic, loaded, errors
        self.transform = np.eye(4) if transform is None else transform

    def GetPath(self): return self.path
    def GetTypeName(self): return self.kind
    def IsActive(self): return True
    def IsDefined(self): return True
    def IsAbstract(self): return False
    def IsLoaded(self): return self.loaded
    def IsValid(self): return True
    def IsPseudoRoot(self): return False
    def GetParent(self): return self.parent
    def GetPrimIndex(self): return SimpleNamespace(localErrors=self.errors)
    def GetAttribute(self, name): return Attr('Z' if name == 'axis' else None)
    def GetAttributes(self): return ()
    def HasAPI(self, api):
        return (api is Collision and self.collision) or (api is Rigid and self.dynamic)


class Collision:
    def __init__(self, prim): self.prim = prim
    def GetCollisionEnabledAttr(self): return Attr(self.prim.enabled)


class Rigid:
    def __init__(self, prim): self.prim = prim
    def GetRigidBodyEnabledAttr(self): return Attr(True)
    def GetKinematicEnabledAttr(self): return Attr(self.prim.kinematic)


class Cube:
    def __init__(self, prim): self.prim = prim
    def GetSizeAttr(self): return Attr(2.)


class CollectorTests(unittest.TestCase):
    def collect(self, prims, *, units=1.):
        robot = Prim('/Franka', kind='Xform', collision=False)
        stage = SimpleNamespace(Traverse=lambda unused: [robot, *prims, Prim('/World/GroundPlane/CollisionPlane', kind='Plane')])
        usd = SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: None),
            TraverseInstanceProxies=lambda value: value, PrimAllPrimsPredicate=None)
        geom = SimpleNamespace(GetStageMetersPerUnit=lambda unused: units, Cube=Cube,
            XformCache=lambda unused: SimpleNamespace(GetLocalToWorldTransform=lambda prim: prim.transform.T))
        physics = SimpleNamespace(CollisionAPI=Collision, RigidBodyAPI=Rigid)
        with patch.dict('sys.modules', {'pxr': SimpleNamespace(Usd=usd, UsdGeom=geom, UsdPhysics=physics)}):
            return capture_physical_obstacles(stage, '/Franka')

    def test_enabled_colliders_only_and_exact_robot_subtree_exclusion(self):
        snapshot = self.collect([Prim('/Franka/Link'), Prim('/FrankaExtra/Box'),
            Prim('/Disabled', enabled=False), Prim('/Visual', collision=False)])
        self.assertEqual([item.path for item in snapshot], ['/FrankaExtra/Box', '/World/GroundPlane/CollisionPlane'])

    def test_stage_units_scale_translation_and_dimensions_once(self):
        transform = np.eye(4)
        transform[0, 3] = 20.
        snapshot = self.collect([Prim('/Box', transform=transform)], units=.01)
        np.testing.assert_allclose(snapshot[0].vertices.mean(0), (.2, 0., 0.))
        np.testing.assert_allclose(np.ptp(snapshot[0].vertices,axis=0), (.02, .02, .02))

    def test_dynamic_ancestor_rejected_but_kinematic_supported(self):
        parent = Prim('/Actor', kind='Xform', collision=False, dynamic=True)
        with self.assertRaisesRegex(ValueError, 'Dynamic external'):
            self.collect([Prim('/Actor/Collider', parent=parent)])
        parent.kinematic = True
        self.assertEqual(len(self.collect([Prim('/Actor/Collider', parent=parent)])), 2)

    def test_unsupported_enabled_geometry_fails_whole_snapshot(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported.*Cylinder'):
            self.collect([Prim('/Box'), Prim('/FlatCylinder', kind='Cylinder')])

    def test_animated_ancestor_and_shape_are_not_frozen_at_default_time(self):
        parent = Prim('/AnimatedParent', kind='Xform', collision=False)
        parent.GetAttributes = lambda: [SimpleNamespace(GetName=lambda: 'xformOp:translate',
            ValueMightBeTimeVarying=lambda: True)]
        with self.assertRaisesRegex(ValueError, 'Animated.*transform'):
            self.collect([Prim('/AnimatedParent/Box', parent=parent)])
        shape = Prim('/AnimatedSize')
        shape.GetAttributes = lambda: [SimpleNamespace(GetName=lambda: 'size',
            ValueMightBeTimeVarying=lambda: True)]
        with self.assertRaisesRegex(ValueError, 'Animated.*geometry'):
            self.collect([shape])

    def test_external_unloaded_and_composition_errors_fail_closed(self):
        for prim in [Prim('/Unloaded', collision=False, loaded=False),
                     Prim('/MissingReference', collision=False, errors=['unresolved'])]:
            with self.assertRaises(ValueError):
                self.collect([prim])

    def test_physical_plane_is_included_even_with_no_fixture(self):
        plane, = self.collect([])
        self.assertEqual(plane.point, (0., 0., 0.))
        self.assertEqual(plane.normal, (0., 0., 1.))


if __name__ == '__main__':
    unittest.main()
