"""Source contract and updater behavior with a controlled monotonic clock."""
import asyncio
from types import SimpleNamespace as NS
import unittest
import numpy as np
from unittest.mock import Mock, patch

from robot_skill_stack.common.types import Pose
from robot_skill_stack.runtime.skill import FailureCode
from robot_skill_stack.world.model.observations import ObjectObservation
from robot_skill_stack.world.model.provider import ObservationBatch
from robot_skill_stack.world.model.updater import WorldModelUpdater
from robot_skill_stack.world.model.world_model import WorldModel


def source():
    return NS(observe=Mock(return_value=ObservationBatch()), forget=Mock(), close=Mock())


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch('time.monotonic', return_value=100.)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.model, self.source = WorldModel(), source()
        self.updater = WorldModelUpdater(self.model, self.source, stale_object_ttl=2.)

    def frame(self, observations):
        self.now.return_value += .2
        self.source.observe.return_value = ObservationBatch(observations, self.now.return_value)
        return self.updater.update()

    def seen(self):
        self.frame([ObjectObservation('cube', pose=Pose([.45, 0, .025]))])
        return self.model.require('cube')

    def test_fresh_empty_and_no_frame_are_distinct(self):
        self.assertEqual(self.updater.health.status, 'waiting')
        obj = self.seen()
        self.assertEqual(self.updater.health.status, 'fresh')
        seen = obj.last_seen
        self.source.observe.return_value = ObservationBatch()
        self.updater.update()
        self.assertTrue(obj.visible)
        self.assertEqual(obj.last_seen, seen)
        self.frame([])
        self.assertFalse(obj.visible)
        self.assertEqual(self.updater.health.status, 'fresh')
        self.assertEqual(obj.last_seen, seen)

    def test_frozen_or_repeated_sample_never_refreshes_cached_state(self):
        obj = self.seen()
        original = obj.last_seen
        self.now.return_value += 1.1
        self.updater.update()  # Source incorrectly repeats its old batch.
        self.assertEqual(self.updater.health.status, 'stale')
        self.assertFalse(obj.visible)
        self.assertEqual(obj.last_seen, original)
        self.now.return_value += 1.
        self.updater.update()
        self.assertFalse(self.model.exists('cube'))
        self.source.forget.assert_called_once_with('cube')
        self.assertEqual(self.updater.update_count, 1)

    def test_failure_is_not_empty_and_requires_a_fresh_sample_to_recover(self):
        obj = self.seen()
        self.source.observe.side_effect = RuntimeError('disconnected')
        self.updater.update()
        self.assertFalse(obj.visible)
        self.assertEqual(self.updater.health.status, 'failed')
        self.assertIn('disconnected', self.updater.last_error)
        self.source.observe.side_effect = None
        self.source.observe.return_value = ObservationBatch()
        self.updater.update()
        self.assertEqual(self.updater.health.status, 'failed')
        self.frame([])
        self.assertEqual(self.updater.health.status, 'fresh')
        self.assertIsNone(self.updater.last_error)
        self.assertFalse(obj.visible)

    def test_same_id_reacquires_before_ttl_and_hint_consumes_only_on_match(self):
        obj = self.seen()
        self.frame([])
        self.model.expect_object_at('cube', [.5, .2, .025])
        self.frame([ObjectObservation('cube', pose=Pose([.5, .2, .025]),
                                      metadata={'association_hint_match': True})])
        self.assertIs(self.model.require('cube'), obj)
        self.assertTrue(obj.visible)
        self.assertFalse(self.model.association_hints())

    def test_held_uncertain_and_place_hint_protect_identity_not_visibility(self):
        for protection in ('held', 'uncertain', 'hint'):
            with self.subTest(protection=protection):
                obj = self.seen()
                if protection == 'hint':
                    self.model.expect_object_at('cube', [.5, .2, .025], ttl=10.)
                else:
                    self.model.set_held('cube', object_offset_in_ee=[0, 0, .03],
                                        uncertain=protection == 'uncertain')
                self.now.return_value += 3.
                self.updater.cleanup()
                self.assertIs(self.model.require('cube'), obj)
                self.assertFalse(obj.visible)
                self.assertEqual(self.updater.clear_lost(), ())
                self.model.clear_held_state()
                self.model.clear_association_hint('cube')
                self.assertEqual(self.updater.cleanup(), ('cube',))

    def test_stale_source_blocks_new_pick_and_place_without_robot_commands(self):
        from tests.unit.test_held_state import HeldStateTests
        # Use the established manipulation fixture; no control emulation here.
        model, backend, runtime = HeldStateTests().stack()
        updater = WorldModelUpdater(model, source())
        for held in (False, True):
            if held:
                model.set_held('target', object_offset_in_ee=[0, 0, .03])
            result = asyncio.run(runtime.execute_async(
                'place' if held else 'pick',
                **({'target': Pose([.45, .25, .05])} if held else {'object_id': 'target'})))
            self.assertEqual(result.failure_code, FailureCode.WORLD_STATE_UNAVAILABLE)
            self.assertEqual(backend.calls, [])

    def test_source_freezing_during_approach_stops_before_closure(self):
        from tests.unit.test_held_state import HeldStateTests
        model, backend, runtime = HeldStateTests().stack()
        updater = WorldModelUpdater(model, source())
        updater.health.last_frame_at = self.now.return_value
        move = backend.move_to_pose_async

        async def freeze_after_move(*args, **kwargs):
            result = await move(*args, **kwargs)
            self.now.return_value += 2.
            return result

        backend.move_to_pose_async = freeze_after_move
        result = asyncio.run(runtime.execute_async('pick', object_id='target'))
        self.assertEqual(result.failure_code, FailureCode.WORLD_STATE_UNAVAILABLE)
        self.assertFalse(backend.closed)
        self.assertIsNone(model.held_object_id)


class GroundTruthContractTests(unittest.TestCase):
    def setUp(self):
        import importlib.util
        from pathlib import Path
        from types import ModuleType
        import sys

        # Double the USD boundary only. The provider, WorldModel and planner are real.
        class Schema:
            def __init__(self, prim):
                self.prim = prim

            def __getattr__(self, name):
                return getattr(self.prim, name)

        def descend(node, predicate):
            yield node
            for child in node.GetChildren():
                yield from descend(child, predicate)

        self.stage = NS(GetPrimAtPath=Mock())
        omni, usd, pxr = ModuleType('omni'), ModuleType('omni.usd'), ModuleType('pxr')
        usd.get_context = lambda: NS(get_stage=lambda: self.stage)
        omni.usd = usd
        pxr.Usd = NS(TimeCode=NS(Default=lambda: None), PrimRange=descend, TraverseInstanceProxies=lambda: True)
        self.geom = NS(BBoxCache=Mock(), Tokens=NS(default_='default'), Xformable=Schema,
                       GetStageMetersPerUnit=lambda stage: 1.)
        for kind in ('Gprim', 'Xform', 'Cube', 'Sphere', 'Cylinder', 'Mesh'):
            setattr(self.geom, kind, type(kind, (Schema,), {}))
        pxr.UsdGeom = self.geom
        path = Path(__file__).resolve().parents[2]/'robot_skill_stack/integrations/isaac/world/ground_truth_provider.py'
        spec = importlib.util.spec_from_file_location('ground_truth_contract', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'omni': omni, 'omni.usd': usd, 'pxr': pxr}):
            spec.loader.exec_module(module)
        self.provider = module.IsaacGroundTruthProvider('/World/Objects')
        self.provider._pose = lambda transform, units: Pose([.45, 0, .04], [1, 0, 0, 0])

    def prim(self, name, kind, children=(), *, linear=None, size=1., radius=.5, height=1., axis='Z', **custom):
        transform = np.eye(4)
        if linear is not None:
            transform[:3,:3] = linear
        def attr(value):
            return NS(Get=lambda: value)
        return NS(IsValid=lambda: True, IsActive=lambda: True, GetCustomData=lambda: custom,
                  IsA=lambda schema: schema.__name__ == kind or schema.__name__ == 'Gprim' and kind != 'Xform',
                  GetName=lambda: name, GetPath=lambda: NS(pathString='/World/Objects/'+name),
                  GetChildren=lambda: children, GetStage=lambda: self.stage,
                  ComputeLocalToWorldTransform=lambda time: transform,
                  GetSizeAttr=lambda: attr(size), GetRadiusAttr=lambda: attr(radius),
                  GetHeightAttr=lambda: attr(height), GetAxisAttr=lambda: attr(axis))

    @staticmethod
    def linear(yaw, scale):
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        return np.diag(scale) @ np.array([[c,s,0], [-s,c,0], [0,0,1]])

    def observe_one(self, prim):
        root = NS(IsValid=lambda: True, GetChildren=lambda: [prim])
        self.stage.GetPrimAtPath.return_value = root
        model = WorldModel()
        WorldModelUpdater(model, self.provider).update()
        return model.require(prim.GetName().lower())

    def test_schema_classes_and_metadata_preserve_worldmodel_identity_and_source_health(self):
        prim = self.prim
        objects = [
            prim('Square', 'Cube'), prim('RandomObject_17', 'Cube'), prim('Ball', 'Sphere'),
            prim('Cube', 'Sphere'), prim('MyCylinder', 'Cylinder'), prim('sphere', 'Mesh'),
            prim('Tagged', 'Mesh', class_name='box', object_id='Kept_17'),
            prim('Override', 'Cube', class_name='sphere'),
            prim('Wrapped', 'Xform', [prim('Container', 'Xform', [prim('Shape', 'Cylinder')])]),
            prim('Group', 'Xform', [prim('A', 'Cube'), prim('B', 'Mesh')]), prim('Empty', 'Xform'),
        ]
        root = NS(IsValid=lambda: True, GetChildren=lambda: objects)
        self.stage.GetPrimAtPath.return_value = root
        provider = self.provider
        provider.object_configs = {provider._object_id(p): NS(size=np.array([.05]*3), graspable=True)
                                   for p in objects}
        model = WorldModel()
        updater = WorldModelUpdater(model, provider)
        batch = provider.observe()
        self.assertIsInstance(batch, ObservationBatch)
        expected = {'square':'cube', 'randomobject_17':'cube', 'ball':'sphere', 'cube':'sphere',
                    'mycylinder':'cylinder', 'sphere':'unknown', 'kept_17':'box', 'override':'sphere',
                    'wrapped':'cylinder', 'group':'unknown', 'empty':'unknown'}
        self.assertEqual({o.object_id:o.class_name for o in batch.observations}, expected)
        self.assertEqual({o.object_id:o.geometry.shape.value for o in batch.observations},
                         {k:'cube' if v == 'box' else v for k,v in expected.items()})
        updater.update()
        existing = model.require('cube')
        updater.update()
        self.assertIs(model.require('cube'), existing)
        self.assertTrue(model.require('cube').visible)
        root.GetChildren = lambda: []
        updater.update()
        self.assertFalse(model.require('cube').visible)
        self.assertEqual(updater.health.status, 'fresh')
        root.IsValid = lambda: False
        updater.update()
        self.assertEqual(updater.health.status, 'failed')
        self.assertIn('Objects root not found', updater.last_error)
        provider.forget('cube')
        updater.close()
        updater.close()

    def test_rotated_55mm_cube_retains_width_and_passes_clearance(self):
        from robot_skill_stack.manipulation.grasping import SimplePrimitiveGraspPlanner

        planner = SimplePrimitiveGraspPlanner(support_plane_z=0.)
        for angle, span in ((0, .055), (25, .07309093), (45, .07778175), (90, .055)):
            with self.subTest(angle=angle):
                cube = self.prim('Square', 'Cube', size=2., linear=self.linear(angle, [.0275]*3))
                obj = self.observe_one(cube)
                np.testing.assert_allclose(obj.geometry.box_size, [.055]*3)
                np.testing.assert_allclose(obj.size, [span, span, .055])
                self.assertAlmostEqual(obj.geometry.yaw, np.deg2rad(angle % 90))
                plan = planner.plan(obj)
                self.assertTrue(plan.ok, plan.message)
                self.assertAlmostEqual(plan.details['required_width_m'], .055)
        large = self.prim('Square', 'Cube', linear=self.linear(25, [.072, .072, .055]))
        plan = planner.plan(self.observe_one(large))
        self.assertFalse(plan.ok)
        self.assertIn('side clearance', plan.message)

    def test_rectangle_swaps_dimensions_with_normalized_yaw(self):
        dims = np.array([.068, .042, .048])
        for angle in (-123, -90, -33, 0, 25, 90, 125, 180):
            with self.subTest(angle=angle):
                obj = self.observe_one(self.prim('Rectangle', 'Cube', linear=self.linear(angle, dims)))
                quarter, degrees = divmod(angle, 90)
                self.assertAlmostEqual(obj.geometry.yaw, np.deg2rad(degrees))
                np.testing.assert_allclose(obj.geometry.box_size, dims[[1,0,2]] if quarter % 2 else dims)
                np.testing.assert_allclose(obj.size, np.abs(self.linear(angle, dims)).sum(axis=0))

    def test_wrapped_shape_uses_its_composed_transform_and_stage_units(self):
        self.geom.GetStageMetersPerUnit = lambda stage: .01
        parent = self.linear(65, [2., 2., 3.])
        child = self.linear(35, [3., 2., 1.])
        shape = self.prim('Body', 'Cube', linear=child @ parent)
        obj = self.observe_one(self.prim('Wrapper', 'Xform', [shape], linear=parent))
        self.assertAlmostEqual(obj.geometry.yaw, np.deg2rad(10))
        np.testing.assert_allclose(obj.geometry.box_size, [.04, .06, .03])
        np.testing.assert_allclose(obj.size, np.abs(child @ parent).sum(axis=0) * .01)

    def test_tagged_mesh_bounds_and_configured_physical_dimensions(self):
        cache = self.provider.bbox_cache
        cache.ComputeUntransformedBound.return_value.ComputeAlignedRange.return_value.GetSize.return_value = [1,1,1]
        mesh = self.prim('Cube', 'Mesh', class_name='cube', linear=self.linear(25, [.05]*3))
        obj = self.observe_one(mesh)
        np.testing.assert_allclose(obj.geometry.box_size, [.05]*3)
        cache.ComputeUntransformedBound.assert_called_once_with(mesh)
        configured = np.array([.06, .04, .045])
        self.provider.object_configs['cube'] = NS(size=configured.copy(), graspable=True)
        for source in (mesh, self.prim('Cube', 'Cube', size=2., linear=self.linear(25, [.05]*3))):
            obj = self.observe_one(source)
            np.testing.assert_allclose(obj.geometry.box_size, configured)
            np.testing.assert_allclose(obj.size, np.abs(self.linear(25, configured)).sum(axis=0))
        np.testing.assert_array_equal(self.provider.object_configs['cube'].size, configured)
        untagged = self.observe_one(self.prim('Cube', 'Mesh', linear=self.linear(25, [.05]*3)))
        self.assertEqual(untagged.geometry.shape.value, 'unknown')
        np.testing.assert_allclose(untagged.size, np.abs(self.linear(25, configured)).sum(axis=0))

    def test_sphere_radius_and_bounds_remain_independent_of_rotation(self):
        sphere = self.prim('Ball', 'Sphere', radius=.012, linear=self.linear(43, [2.]*3))
        obj = self.observe_one(sphere)
        self.assertAlmostEqual(obj.geometry.radius, .024)
        np.testing.assert_allclose(obj.size, [.048]*3)
        linear = self.linear(43, [2., 1., 1.])
        ellipse = self.observe_one(self.prim('Ball', 'Sphere', radius=.012, linear=linear))
        self.assertEqual(ellipse.class_name, 'sphere')
        self.assertEqual(ellipse.geometry.shape.value, 'unknown')
        np.testing.assert_allclose(ellipse.size, .024*np.linalg.norm(linear, axis=0))

    def test_authored_cylinder_axis_and_radial_scale(self):
        for i, axis in enumerate('XYZ'):
            with self.subTest(axis=axis):
                scales = np.full(3, 2.)
                scales[i] = 3.
                obj = self.observe_one(self.prim('Tube', 'Cylinder', axis=axis, radius=.01, height=.04,
                                                 linear=self.linear(31, scales)))
                direction = self.linear(31, [1.]*3)[i]
                np.testing.assert_allclose(obj.geometry.axis, direction)
                self.assertAlmostEqual(obj.geometry.radius, .02)
                self.assertAlmostEqual(obj.geometry.length, .12)
                np.testing.assert_allclose(obj.size, .12*abs(direction) + .04*np.sqrt(1-direction**2))
        elliptical = self.prim('Tube', 'Cylinder', axis='X', radius=.01, height=.04,
                               linear=self.linear(31, [3., 1., 2.]))
        self.assertEqual(self.observe_one(elliptical).geometry.shape.value, 'unknown')

    def test_sheared_and_degenerate_objects_do_not_offer_grasp_primitives(self):
        sheared = self.linear(30, [1.]*3) @ np.diag([.08, .04, .05])
        for linear in (sheared, np.diag([.06, 0., .05])):
            obj = self.observe_one(self.prim('Box', 'Cube', linear=linear))
            self.assertEqual(obj.geometry.shape.value, 'unknown')
        obj = self.observe_one(self.prim('Ball', 'Sphere', radius=.02, linear=sheared))
        self.assertEqual(obj.geometry.shape.value, 'unknown')
