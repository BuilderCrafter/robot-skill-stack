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
    def test_schema_classes_and_metadata_preserve_worldmodel_identity_and_source_health(self):
        import importlib.util
        from pathlib import Path
        from types import ModuleType
        import sys
        # Only USD access is doubled; observe, ID/config mapping and geometry are production code.
        stage = NS(GetPrimAtPath=Mock())
        def prim(name, kind, children=(), **custom):
            return NS(IsValid=lambda: True, IsActive=lambda: True, GetCustomData=lambda: custom,
                      IsA=lambda schema: kind == schema or schema == 'Gprim' and kind != 'Xform',
                      GetName=lambda: name, GetPath=lambda: NS(pathString='/World/Objects/'+name),
                      GetChildren=lambda: children)

        def descend(node, predicate):
            yield node
            for child in node.GetChildren():
                yield from descend(child, predicate)

        objects = [
            prim('Square', 'Cube'), prim('RandomObject_17', 'Cube'), prim('Ball', 'Sphere'),
            prim('Cube', 'Sphere'), prim('MyCylinder', 'Cylinder'), prim('sphere', 'Mesh'),
            prim('Tagged', 'Mesh', class_name='box', object_id='Kept_17'),
            prim('Override', 'Cube', class_name='sphere'),
            prim('Wrapped', 'Xform', [prim('Container', 'Xform', [prim('Shape', 'Cylinder')])]),
            prim('Group', 'Xform', [prim('A', 'Cube'), prim('B', 'Mesh')]), prim('Empty', 'Xform'),
        ]
        root = NS(IsValid=lambda: True, GetChildren=lambda: objects)
        stage.GetPrimAtPath.return_value = root
        omni, usd, pxr = ModuleType('omni'), ModuleType('omni.usd'), ModuleType('pxr')
        usd.get_context = lambda: NS(get_stage=lambda: stage)
        omni.usd = usd
        pxr.Usd = NS(TimeCode=NS(Default=lambda: None), PrimRange=descend, TraverseInstanceProxies=lambda: True)
        pxr.UsdGeom = NS(BBoxCache=Mock(), Tokens=NS(default_='default'), Xform='Xform',
                         Gprim='Gprim', Cube='Cube', Sphere='Sphere', Cylinder='Cylinder')
        path = Path(__file__).resolve().parents[2]/'robot_skill_stack/integrations/isaac/world/ground_truth_provider.py'
        spec = importlib.util.spec_from_file_location('ground_truth_contract', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'omni': omni, 'omni.usd': usd, 'pxr': pxr}):
            spec.loader.exec_module(module)
            provider = module.IsaacGroundTruthProvider('/World/Objects', {
                module.IsaacGroundTruthProvider._object_id(p): NS(size=np.array([.05]*3), graspable=True)
                for p in objects})
            provider._pose = lambda prim: Pose([.45, 0, .025], [1, 0, 0, 0])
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
