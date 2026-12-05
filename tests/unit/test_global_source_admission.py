"""Global requests pin fresh GT or RGB-D mapping evidence before motion."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt import GlobalRrtStrategy
from robot_skill_stack.world.spatial_mapping.frozen import select_mapping_publication
from robot_skill_stack.world.spatial_mapping.reconstruction import InferredGeometry
from tests.unit import test_frozen_rgbd_world as frozen_tests
from tests.unit.test_global_motion_strategy import Backend,Planner
from tests.unit.test_rgbd_reconstruction import model


class RgbdAdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fixture=frozen_tests.FrozenRgbdCaptureTests();self.source=self.fixture.prepared(support=0., obstacle_representation='reconstructed')
        self.addCleanup(self.fixture.doCleanups)
        self.current=self.source;self.number=2;self.attach()
        self.backend=Backend()
        self.planner=Planner()
        self.factories=[];self.captures=[]
        def select(source):
            self.assertFalse(self.backend.robot.actions)
            self.captures.append((self.backend.updates, source))
            return select_mapping_publication(source)
        selector = patch('robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt.select_mapping_publication',
                         side_effect=select)
        self.selection = selector.start()
        self.addCleanup(selector.stop)
        def factory(*a,**k):self.factories.append(True);return self.planner
        self.strategy=GlobalRrtStrategy(self.backend,
            mapping_source_provider=lambda:self.current,
            planner_factory=factory,action_factory=lambda **k:NS(**k),
            clock=lambda:self.fixture.clock[0])
        self.addCleanup(self.strategy.close)
        self.target=Pose([.1,0,0],[1.,0,0,0])
        self.backend.on_update=self.update

    def attach(self,status='qualified'):
        self.source._published=replace(self.source._published,inferred=InferredGeometry(
            () if status in ('rejected','empty') else (model(center=(0,0,1),dimensions=(.5,.5,.5)),),
            'unsupported hidden bound' if status=='rejected' else None))

    def publish(self,status='qualified'):
        self.number+=1
        self.fixture.publish(self.source,self.number,self.fixture.clock[0]-.05)
        self.attach(status)

    def update(self,backend):
        self.fixture.clock[0]+=.1
        if self.strategy._state=='waiting_for_mapping':
            self.assertFalse(backend.robot.actions)
            self.publish()

    async def failed(self,code):
        result=await self.strategy.move_to_pose_async(self.target)
        self.assertFalse(result.ok);self.assertEqual(result.details['failure_code'],code)
        self.assertFalse(self.backend.robot.actions);self.assertFalse(self.factories)
        return result

    async def test_fresh_current_source_deterministically_waits_for_one_new_publication(self):
        initial=self.source.snapshot();self.assertTrue(initial.health['fresh'])
        result=await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok)
        frozen = self.strategy.last_plan_trace['mapping']
        self.assertEqual((frozen.generation, frozen.revision), (initial.generation, initial.revision+1))
        self.assertEqual(result.details['mapping_source_admission']['selected_identity'],
                         (frozen.generation, frozen.revision, frozen.timestamp))
        self.assertEqual(self.captures, [(1, self.source)])
        self.assertTrue(self.backend.robot.actions)

    async def test_no_publication_times_out_without_capture_planner_or_commands(self):
        self.backend.on_update=lambda backend:self.fixture.clock.__setitem__(0,self.fixture.clock[0]+1.)
        result=await self.failed('planning_source_timeout')
        self.assertFalse(self.captures);self.assertGreaterEqual(result.details['mapping_source_admission']['wait_seconds'],5.)

    async def test_cancellation_propagates_and_cancels_pending_update_without_commands(self):
        started=asyncio.Event();closed=[]
        async def stalled():
            started.set()
            try:await asyncio.Event().wait()
            finally:closed.append(True)
        self.backend._next_update=stalled
        task=asyncio.create_task(self.strategy.move_to_pose_async(self.target))
        await started.wait();task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertTrue(closed);self.assertFalse(self.captures);self.assertFalse(self.backend.robot.actions)

    async def test_stop_play_reset_cannot_resume_wait_on_new_generation(self):
        self.backend.on_update=lambda backend:self.source.reset()
        await self.failed('planning_source_generation_changed')
        self.assertFalse(self.captures)

    async def test_source_error_and_recovery_cannot_hide_failure_barrier(self):
        def error(backend):
            self.source.note_source_failure('robot pose capture failed')
            self.fixture.clock[0]+=.1;self.publish()
        self.backend.on_update=error
        await self.failed('planning_source_unavailable')
        self.assertEqual(self.source.health['failures'],1)

    async def test_first_selected_geometry_rejection_is_not_an_exposure_search(self):
        def rejected(backend):self.fixture.clock[0]+=.1;self.publish('rejected')
        self.backend.on_update=rejected
        await self.failed('planning_source_reconstruction')
        self.assertEqual(self.captures, [(1, self.source)])
        self.assertEqual(self.source.health['published'],3)

    async def test_selected_publication_expiring_during_capture_is_not_retried(self):
        original = self.selection.side_effect
        def expire(source):
            self.fixture.clock[0] += 1.1
            return original(source)
        self.selection.side_effect = expire
        await self.failed('planning_source_stale')
        self.assertEqual(len(self.captures),1)

    async def test_publication_replaced_before_final_selection_is_refused(self):
        original = self.selection.side_effect
        def newer(source):
            self.fixture.clock[0] += .1
            self.publish()
            return original(source)
        self.selection.side_effect = newer
        await self.failed('planning_source_changed')
        self.assertEqual(len(self.captures),1)

    async def test_occupied_rgbd_uses_current_publication(self):
        self.source.settings = replace(self.source.settings, obstacle_representation='occupied')
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        self.assertNotIn('mapping_source_admission', result.details)
        self.assertEqual(self.captures, [(0, self.source)])

    async def test_fingers_changed_during_admission_reject_before_capture(self):
        def opening(backend):self.update(backend);backend.robot.q[[0,8]]=.04
        self.backend.on_update=opening
        await self.failed('unsupported_gripper_configuration')
        self.assertFalse(self.captures)


class GroundTruthPlanningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from robot_skill_stack.world.spatial_mapping import MappingService, ObstacleExtractionSettings
        from tests.unit.test_spatial_mapping_runtime import ManualWorker, settings
        self.now = 10.2
        self.source = MappingService(settings(enabled=True, max_frame_age=.01), worker_factory=ManualWorker,
            clock=lambda: self.now, obstacle_settings=ObstacleExtractionSettings())
        self.addCleanup(self.source.close)
        self.backend, self.planner = Backend(), Planner()
        self.strategy = GlobalRrtStrategy(self.backend, mapping_source_provider=lambda: self.source,
            planner_factory=lambda *args, **kwargs: self.planner, action_factory=lambda **kw: NS(**kw))
        self.target = Pose([.1, 0., 0.], [1., 0., 0., 0.])

    def publish(self, items=()):
        from robot_skill_stack.world.spatial_mapping import MappingInput
        from robot_skill_stack.world.spatial_mapping.geometry import GroundTruthInput
        self.source.submit(MappingInput(ground_truth=GroundTruthInput(10., items)))
        self.source._worker.finish()
        self.assertTrue(self.source.poll().accepted)

    async def test_first_empty_publication_admits_plan_with_only_physical_floor(self):
        def first(backend):
            self.assertFalse(backend.robot.actions)
            self.publish()
            backend.on_update = None
        self.backend.on_update = first
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        trace = self.strategy.last_plan_trace
        self.assertEqual(trace['mapping'].obstacles.boxes, ())
        self.assertEqual(self.planner.boxes, ())
        self.assertEqual(result.details['mapping_source_admission']['selected_identity'], (0, 1, 10.))

    async def test_current_gt_boxes_reach_planner_and_remain_pinned(self):
        from robot_skill_stack.world.spatial_mapping.geometry import GeometryItem
        self.publish((GeometryItem(np.array([0.,0.,0.]), np.array([.3,.1,.1])),))
        self.backend.on_update = lambda backend: self.source.reset()
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        self.assertNotIn('mapping_source_admission', result.details)
        trace = self.strategy.last_plan_trace
        self.assertIs(self.planner.boxes, trace['mapping'].obstacles.boxes)
        self.assertEqual(len(self.planner.boxes), 1)
        self.assertEqual(trace['mapping'].timestamp, 10.)

    async def test_stale_and_unavailable_gt_issue_no_commands(self):
        self.publish()
        accepted = self.source._published
        for now, packet, code in ((10.2, None, 'planning_source_unavailable'),
                                  (11., accepted.obstacles, 'planning_source_stale')):
            self.now = now
            self.source._published = replace(accepted, obstacles=packet)
            result = await self.strategy.move_to_pose_async(self.target)
            self.assertEqual(result.details['failure_code'], code)
            self.assertFalse(self.backend.robot.actions)
            self.assertFalse(self.planner.calls)
