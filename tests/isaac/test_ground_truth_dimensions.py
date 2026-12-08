"""Run with ./run_isaac_python.sh tests/isaac/test_ground_truth_dimensions.py."""
from pathlib import Path
import math
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class NativeGroundTruthDimensions(unittest.TestCase):
    def setUp(self):
        import omni.usd
        from pxr import Usd, UsdGeom
        from robot_skill_stack.integrations.isaac.world.ground_truth_provider import IsaacGroundTruthProvider

        self.Usd = Usd
        self.Geom = UsdGeom
        self.root = '/World/FinalPerceptionObjects'
        mask = Usd.StagePopulationMask()
        mask.Add(self.root)
        mask.Add('/Prototype')
        self.stage = Usd.Stage.OpenMasked(str(ROOT / 'scenes/multiview_perception_final.usda'), mask,
                                          Usd.Stage.LoadNone)
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        context = patch.object(omni.usd, 'get_context')
        context.start().return_value.get_stage.return_value = self.stage
        self.addCleanup(context.stop)
        self.provider = IsaacGroundTruthProvider(self.root)

    def objects(self):
        return {obj.object_id: obj for obj in self.provider.observe().observations}

    def test_square_and_rectangle_on_the_shipped_stage(self):
        from robot_skill_stack.common.rotations import quat_matrix
        square = self.stage.GetPrimAtPath(self.root + '/Square')
        for angle, span in ((0, .055), (25, .07309093), (45, .07778175), (90, .055)):
            with self.subTest(angle=angle):
                square.GetAttribute('xformOp:rotateZ').Set(angle)
                obj = self.objects()['square']
                np.testing.assert_allclose(obj.geometry.box_size, [.055]*3)
                np.testing.assert_allclose(obj.size, [span, span, .055])
                self.assertAlmostEqual(obj.geometry.yaw, math.radians(angle % 90))
                rotation = quat_matrix(obj.pose.orientation)
                self.assertAlmostEqual(math.atan2(rotation[1, 0], rotation[0, 0]), math.radians(angle))
        rectangle = self.objects()['rectangle']
        self.assertAlmostEqual(rectangle.geometry.yaw, math.radians(57))
        np.testing.assert_allclose(rectangle.geometry.box_size, [.042, .068, .048])

    def test_wrapped_and_instanced_child_uses_composed_xyz_axes(self):
        from pxr import Gf
        layer = self.stage.GetSessionLayer()
        with self.Usd.EditContext(self.stage, layer):
            proto = self.Geom.Xform.Define(self.stage, '/Prototype')
            child = self.Geom.Cube.Define(self.stage, '/Prototype/Body')
            child.CreateSizeAttr(1.)
            child.AddTranslateOp().Set(Gf.Vec3d(.1, 0, 0))
            child.AddRotateZOp().Set(35)
            child.AddScaleOp().Set(Gf.Vec3f(.06, .04, .03))
            instance = self.Geom.Xform.Define(self.stage, self.root + '/Instance')
            instance.GetPrim().GetReferences().AddInternalReference(proto.GetPath())
            instance.GetPrim().SetInstanceable(True)
            instance.AddTranslateOp().Set(Gf.Vec3d(.3, -.2, .05))
            instance.AddRotateZOp().Set(65)
            instance.AddScaleOp().Set(Gf.Vec3f(2, 2, 3))
        self.assertTrue(instance.GetPrim().IsInstance())
        obj = self.objects()['instance']
        a = math.radians(65)
        np.testing.assert_allclose(obj.pose.position, [.3 + .2*math.cos(a), -.2 + .2*math.sin(a), .05])
        np.testing.assert_allclose(obj.geometry.box_size, [.08, .12, .09])
        self.assertAlmostEqual(obj.geometry.yaw, math.radians(10))
        b = math.radians(10)
        np.testing.assert_allclose(obj.size, [.08*math.cos(b) + .12*math.sin(b),
                                              .08*math.sin(b) + .12*math.cos(b), .09])

    def test_rotated_y_axis_cylinder_and_sheared_sphere(self):
        from pxr import Gf
        cyl = self.Geom.Cylinder.Define(self.stage, self.root + '/Tube')
        cyl.CreateAxisAttr('Y')
        cyl.CreateRadiusAttr(.01)
        cyl.CreateHeightAttr(.03)
        cyl.AddRotateXOp().Set(30)
        cyl.AddScaleOp().Set(Gf.Vec3f(2, 3, 2))
        sphere = self.Geom.Sphere.Define(self.stage, self.root + '/Ellipsoid')
        sphere.CreateRadiusAttr(.02)
        shear = Gf.Matrix4d(1.)
        shear.SetRow(1, Gf.Vec4d(.5, 1, 0, 0))
        sphere.AddTransformOp().Set(shear)
        objects = self.objects()
        g = objects['tube'].geometry
        axis = np.array([0., math.cos(math.pi/6), .5])
        np.testing.assert_allclose(g.axis, axis, atol=1e-9)
        self.assertAlmostEqual(g.length, .09)
        self.assertAlmostEqual(g.radius, .02)
        np.testing.assert_allclose(objects['tube'].size, .09*abs(axis) + .04*np.sqrt(1-axis**2))
        self.assertEqual(objects['ellipsoid'].geometry.shape.value, 'unknown')
        np.testing.assert_allclose(objects['ellipsoid'].size, [.04*math.sqrt(1.25), .04, .04])


if __name__ == '__main__':
    import sys
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True})
    import omni.kit.app
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NativeGroundTruthDimensions)
    result = unittest.TextTestRunner(stream=sys.stdout).run(suite)
    exit_code = 0 if result.wasSuccessful() else 1
    omni.kit.app.get_app().post_uncancellable_quit(exit_code)
    while app.is_running():
        app.update()
    if not app.is_exiting():
        app.close()
    raise SystemExit(exit_code)
