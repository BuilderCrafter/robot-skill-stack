import unittest
import numpy as np

from robot_skill_stack.integrations.isaac.config import SceneGeometry
from robot_skill_stack.world.common.point_clouds import crop_workspace, fuse_clouds, project_depth
from robot_skill_stack.world.perception.multiview.fitting import SurfaceFitter
from tests.support.multiview_fixtures import analytic_frames
from tests.support.primitive_scene import Solid


class SurfaceFittingTests(unittest.TestCase):
    def setUp(self):
        self.fitter = SurfaceFitter()
        self.scene = SceneGeometry(0., [.2, -.4, 0], [.7, .4, .22])

    def clouds(self, solid):
        return [crop_workspace(project_depth(f, stride=1)[0], self.scene)
                for f in analytic_frames([solid])]

    def test_fused_boxes_spheres_and_upright_and_lying_cylinders(self):
        for solid in (Solid('cube', size=(.06, .04, .05), yaw=.43),
                      Solid('sphere', radius=.025),
                      Solid('cylinder', center=(.45, 0, .05), radius=.02, length=.10),
                      Solid('cylinder', center=(.45, 0, .02), radius=.02, length=.10,
                            axis=(np.cos(.43), np.sin(.43), 0.))):
            with self.subTest(shape=solid.shape, axis=solid.axis):
                fit = self.fitter.fit(fuse_clouds(self.clouds(solid)))
                self.assertEqual(fit.geometry.shape.value, solid.shape, fit.geometry.scores)
                self.assertLess(np.linalg.norm(fit.center-solid.center), .004)
                if solid.shape == 'cylinder':
                    self.assertLess(abs(fit.geometry.radius-solid.radius), .003)
                    self.assertGreater(abs(np.dot(fit.geometry.axis, solid.axis)), .995)

    def test_duplicate_views_do_not_inflate_confidence(self):
        clouds = self.clouds(Solid('sphere'))
        first = self.fitter.fit(fuse_clouds(clouds))
        duplicate = self.fitter.fit(fuse_clouds(clouds+[np.repeat(clouds[0], 5, axis=0)]))
        self.assertEqual(first.geometry.shape, duplicate.geometry.shape)
        self.assertLess(abs(first.geometry.confidence-duplicate.geometry.confidence), .03)

    def test_small_planar_and_unsupported_geometry_remains_unknown(self):
        for points in (np.zeros((3, 3)), np.c_[np.random.default_rng(1).uniform(.4, .45, (100, 2)),
                                             np.full(100, .05)]):
            self.assertEqual(self.fitter.fit(points).geometry.shape.value, 'unknown')
        fit = self.fitter.fit(fuse_clouds(self.clouds(Solid('ellipsoid', size=(.08, .04, .05)))))
        self.assertEqual(fit.geometry.shape.value, 'unknown', fit.geometry.scores)

    def test_circular_cap_and_sparse_walls_do_not_become_box(self):
        angle, radius = np.meshgrid(np.linspace(0, 2*np.pi, 64, endpoint=False), np.linspace(0, .03, 16))
        cap = np.c_[.45+radius.ravel()*np.cos(angle.ravel()),
                    radius.ravel()*np.sin(angle.ravel()), np.full(angle.size, .05)]
        side_angle = np.linspace(0, 2*np.pi, 16, endpoint=False)
        wall = np.c_[.45+.03*np.cos(side_angle), .03*np.sin(side_angle), np.full(16, .025)]
        fit = SurfaceFitter().fit(np.r_[cap, wall])
        self.assertEqual(fit.geometry.shape.value, 'unknown', fit.geometry.scores)

    def test_elevated_sphere_fit_keeps_measured_center(self):
        center = np.array([.45, 0., .05])
        radius = .03
        angle, height = np.meshgrid(np.linspace(0, 2*np.pi, 48, endpoint=False), np.linspace(0, 1, 16))
        radial = np.sqrt(1 - height.ravel()**2)
        points = center + radius*np.c_[radial*np.cos(angle.ravel()), radial*np.sin(angle.ravel()), height.ravel()]
        fit = self.fitter.fit(points)
        result = self.fitter.finalize(fit, points)
        self.assertEqual(result.geometry.shape.value, 'sphere')
        self.assertFalse(result.geometry.metadata['parameter_observable'])
        np.testing.assert_allclose(result.center, center, atol=.001)


if __name__ == '__main__':
    unittest.main()
