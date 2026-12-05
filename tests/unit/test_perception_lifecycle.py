from __future__ import annotations
from contextlib import ExitStack
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.world.common.shared_frames import SharedFramePool
from robot_skill_stack.world.model.updater import WorldModelUpdater
from robot_skill_stack.world.model.world_model import WorldModel
from robot_skill_stack.world.perception import build_perception_provider
from tests.support.primitive_scene import FrameCamera, Solid, render


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sphere = render([Solid('sphere')])
        cls.empty = render([])

    def setUp(self):
        self.clock = patch('time.monotonic', return_value=100.)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.camera = FrameCamera(self.sphere)
        cfg = load_scene_config('config/scenes/playground.toml')
        cfg = replace(cfg, world=replace(cfg.world, stale_object_ttl=2.))
        self.provider = build_perception_provider('perception', self.camera, scene=cfg.scene)
        self.model = WorldModel()
        self.updater = WorldModelUpdater(self.model, self.provider, stale_object_ttl=2.)

    def advance(self, seconds):
        self.now.return_value += seconds

    def step(self, frame=None, seconds=.2):
        self.advance(seconds)
        if frame is not None:
            self.camera.push(frame)
        return self.updater.update()

    def confirmed(self):
        for _ in range(3):
            self.step(self.sphere)
        self.assertEqual(len(self.model.objects()), 1)
        return self.model.objects()[0].object_id

    def assert_forgotten(self, object_id):
        self.assertFalse(self.model.exists(object_id))
        self.assertIsNone(self.provider.tracker.get(object_id))
        self.assertIsNone(self.provider.get_mask(object_id))
        self.assertIsNone(self.provider.get_point_cloud(object_id))
        self.assertNotIn(object_id, self.model._association_hints)

    def test_confirmation_requires_distinct_camera_frames(self):
        self.step(self.sphere)
        self.step()
        self.step()
        self.assertFalse(self.model.objects())
        self.assertEqual(self.provider.tracker.tracks()[0].hits, 1)
        self.step(self.sphere)
        self.assertFalse(self.model.objects())
        self.step(self.sphere)
        self.assertEqual(len(self.model.objects()), 1)

    def test_automatic_expiry_removes_tracker_world_and_lazy_geometry(self):
        object_id = self.confirmed()
        self.step(self.empty)
        self.assertFalse(self.model.require(object_id).visible)
        self.advance(2.1)
        self.updater.cleanup()
        self.assert_forgotten(object_id)
        new_id = self.confirmed()
        self.assertNotEqual(new_id, object_id)

    def test_rgbd_empty_frame_and_unavailable_frame_have_distinct_batches(self):
        self.camera.push(self.empty)
        batch = self.provider.observe()
        self.assertEqual(batch.observations, [])
        self.assertIsNotNone(batch.timestamp)
        repeated = self.provider.observe()
        self.assertIsNone(repeated.timestamp)
        self.camera.get_frame_token = lambda: None
        self.camera.push(self.sphere)
        self.assertIsNone(self.provider.observe().timestamp)

    def test_camera_exception_invalidates_visibility_until_a_new_frame(self):
        object_id = self.confirmed()
        depth = self.camera.get_depth
        self.camera.get_depth = Mock(side_effect=RuntimeError('camera disconnected'))
        self.step(self.sphere)
        self.assertEqual(self.updater.health.status, 'failed')
        self.assertFalse(self.model.require(object_id).visible)
        self.camera.get_depth = depth
        self.step()  # Cached camera token cannot resolve a source failure.
        self.assertEqual(self.updater.health.status, 'failed')
        self.step(self.sphere)
        self.assertTrue(self.model.require(object_id).visible)
        self.assertEqual(self.updater.health.status, 'fresh')

    def test_held_object_and_track_are_protected(self):
        object_id = self.confirmed()
        self.model.set_held(object_id)
        self.step(self.empty, seconds=10.)
        self.assertTrue(self.model.exists(object_id))
        self.assertIsNotNone(self.provider.tracker.get(object_id))
        self.assertEqual(self.updater.clear_lost(), ())
        self.model.set_held(None)
        self.updater.cleanup()
        self.assert_forgotten(object_id)

    def test_long_distance_place_reacquisition_preserves_id(self):
        object_id = self.confirmed()
        self.model.set_held(object_id)
        self.step(self.empty, seconds=3.)
        target = [.45, .25, .025]
        self.model.expect_object_at(object_id, target, ttl=10., reason='place')
        self.model.set_held(None)
        self.step(render([Solid('sphere', center=tuple(target))]))
        self.assertEqual([o.object_id for o in self.model.objects()], [object_id])
        self.assertTrue(self.model.require(object_id).visible)
        self.assertFalse(self.model.association_hints())

    def test_cube_yaw_updates_through_full_pipeline(self):
        for _ in range(3):
            self.step(render([Solid('cube')]))
        object_id = self.model.objects()[0].object_id
        for yaw in (.52, 1.04, .03):
            self.step(render([Solid('cube', yaw=yaw)]))
            obj = self.model.require(object_id)
            self.assertEqual(obj.geometry.shape.value, 'cube')
            error = abs((obj.geometry.yaw-yaw+np.pi/4) % (np.pi/2)-np.pi/4)
            self.assertLess(error, np.deg2rad(5))

    def test_multiple_primitives_and_unknown_reach_world_model(self):
        solids = [Solid('cube', center=(.34, -.15, .025), yaw=.52),
                  Solid('sphere'), Solid('cylinder', center=(.52, .18, .05), radius=.02),
                  Solid('ellipsoid', center=(.6, -.15, .025), size=(.08, .05, .05))]
        frame = render(solids)
        for _ in range(3):
            self.step(frame)
        self.assertEqual(len(self.model.objects()), 4)
        self.assertEqual({o.class_name for o in self.model.objects()}, {'cube', 'sphere', 'cylinder', None})
        unknown = next(o for o in self.model.objects() if o.class_name is None)
        self.assertTrue(unknown.visible)
        self.assertEqual(unknown.geometry.shape.value, 'unknown')

    def test_v1_shared_acquisition_preserves_owned_buffers_and_original_time(self):
        provider = self.provider
        pool=SharedFramePool({'A':provider.camera}, clock=lambda:99.8,
            token_reader=lambda camera:(camera.token,camera.token/10))
        self.addCleanup(pool.close)
        shared=pool.batch('semantic', ('A',))
        with ExitStack() as stack:
            for name in ('get_depth','get_rgb','get_world_from_camera_transform','get_frame_token'):
                stack.enter_context(patch.object(provider.camera,name,
                    side_effect=AssertionError('Shared acquisition must not reread the camera')))
            prepared=provider.acquire(frames=shared)
            self.assertIsNone(provider.acquire(frames=shared))
        self.assertEqual(prepared.timestamp,99.8)
        for name in ('depth','rgb','world_from_camera'):
            self.assertIs(getattr(prepared.frame,name),getattr(shared[0],name))
            with self.assertRaises(ValueError):
                getattr(prepared.frame,name).setflags(write=True)
        np.testing.assert_array_equal(prepared.frame.intrinsics,provider.localizer.K)


if __name__ == '__main__':
    unittest.main(verbosity=2)
