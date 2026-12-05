"""Frozen-source isolation and static executor behavior without simulator SDK."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.integrations.isaac.manipulation.motion.frozen_rgbd import (
    SUPPORT_PLANE_PATH, capture_mapping_world, capture_known_support,
)
from robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt import GlobalRrtStrategy
from robot_skill_stack.integrations.isaac.manipulation.motion.collision_model import load_enhanced_collision_model
from robot_skill_stack.integrations.isaac.manipulation.motion.static_world import (
    StaticWorldError, StaticWorldSnapshot, obstacle_from_primitive,
)
from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure
from robot_skill_stack.common.types import Pose
from tests.unit.test_global_motion_strategy import Backend, Planner
from tests.unit.test_global_static_world import Collision, Prim, Rigid


def support():
    obstacle, domain = obstacle_from_primitive(SUPPORT_PLANE_PATH, 'Plane', np.eye(4))
    return obstacle, domain, 1.


class NumericSourceTests(unittest.TestCase):
    def test_known_support_never_traverses_or_reads_fixture_prims(self):
        floor = Prim(SUPPORT_PLANE_PATH,kind='Plane')
        requested = []
        def get(path):
            requested.append(path)
            if path!=SUPPORT_PLANE_PATH:raise AssertionError('Fixture GT read')
            return floor
        stage = NS(GetPrimAtPath=get,Traverse=Mock(side_effect=AssertionError('No scene traversal')))
        usd = NS(TimeCode=NS(Default=lambda:None))
        geom = NS(GetStageMetersPerUnit=lambda stage:1.,XformCache=lambda stamp:NS(GetLocalToWorldTransform=lambda prim:prim.transform.T))
        physics = NS(CollisionAPI=Collision,RigidBodyAPI=Rigid)
        backend = NS(robot=NS(prim_path='/Franka',get_world_pose=lambda:(np.zeros(3),[1.,0.,0.,0.])))
        with patch.dict('sys.modules', {'pxr': NS(Usd=usd, UsdGeom=geom, UsdPhysics=physics)}):
            obstacle, domain, _ = capture_known_support(backend,stage=stage)
        self.assertEqual(requested,[SUPPORT_PLANE_PATH])
        self.assertEqual((obstacle.source_kind, domain.path), ('Plane', SUPPORT_PLANE_PATH))
        stage.Traverse.assert_not_called()

    def test_fixture_cube_named_like_floor_is_rejected_instead_of_leaking_geometry(self):
        floor = Prim(SUPPORT_PLANE_PATH,kind='Cube')
        stage = NS(GetPrimAtPath=lambda path:floor)
        usd = NS(TimeCode=NS(Default=lambda:None))
        geom = NS(GetStageMetersPerUnit=lambda stage:1.,XformCache=lambda stamp:None)
        physics = NS(CollisionAPI=Collision,RigidBodyAPI=Rigid)
        backend = NS(robot=NS(prim_path='/Franka',get_world_pose=lambda:(np.zeros(3),[1.,0.,0.,0.])))
        with patch.dict('sys.modules', {'pxr': NS(Usd=usd, UsdGeom=geom, UsdPhysics=physics)}):
            with self.assertRaisesRegex(StaticWorldError,'actual Plane'):
                capture_known_support(backend,stage=stage)


class SourceAdapterTests(unittest.TestCase):
    def test_worker_geometry_and_original_publication_survive_source_reset(self):
        from tests.unit.test_frozen_rgbd_world import FrozenRgbdCaptureTests
        fixture = FrozenRgbdCaptureTests()
        self.addCleanup(fixture.doCleanups)
        source = fixture.prepared()
        with patch('robot_skill_stack.integrations.isaac.manipulation.motion.frozen_rgbd.capture_known_support',
                   return_value=support()) as floor:
            backend = NS(robot=NS(prim_path='/Franka'))
            world, view = capture_mapping_world(backend, source)
        floor.assert_called_once_with(backend)
        source.reset()
        self.assertEqual(world.timestamp, view.timestamp)
        self.assertEqual(world.obstacles[0], support()[0])
        self.assertEqual(len(world.obstacles), 1 + len(view.obstacles.boxes))
        for actual, box in zip(world.obstacles[1:], view.obstacles.boxes):
            self.assertEqual(actual.position, box.center)
            self.assertEqual(actual.dimensions, box.dimensions)
            self.assertEqual(actual.orientation, box.orientation)
            self.assertEqual(actual.path, '/__mapping__/' + box.id)

    def test_support_failure_has_its_own_source_diagnostic(self):
        from tests.unit.test_frozen_rgbd_world import FrozenRgbdCaptureTests
        fixture = FrozenRgbdCaptureTests()
        self.addCleanup(fixture.doCleanups)
        source = fixture.prepared()
        with patch('robot_skill_stack.integrations.isaac.manipulation.motion.frozen_rgbd.capture_known_support',
                   side_effect=StaticWorldError('Support unavailable')), self.assertRaises(PlanningFailure) as caught:
            capture_mapping_world(object(), source)
        self.assertEqual(caught.exception.code,'planning_source_support')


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
        floor = patch('robot_skill_stack.integrations.isaac.manipulation.motion.frozen_rgbd.capture_known_support',
                      return_value=support())
        self.floor = floor.start()
        self.addCleanup(floor.stop)

    def publish(self, items=()):
        from robot_skill_stack.world.spatial_mapping import MappingInput
        from robot_skill_stack.world.spatial_mapping.geometry import GroundTruthInput
        self.source.submit(MappingInput(ground_truth=GroundTruthInput(10., items)))
        self.source._worker.finish()
        self.assertTrue(self.source.poll().accepted)

    async def test_first_empty_publication_admits_stock_plan_with_only_physical_floor(self):
        def first(backend):
            self.assertFalse(backend.robot.actions)
            self.publish()
            backend.on_update = None
        self.backend.on_update = first
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        trace = self.strategy.last_plan_trace
        self.assertEqual(trace['mapping'].obstacles.boxes, ())
        self.assertEqual(trace['snapshot'].obstacles, (support()[0],))
        self.assertEqual(result.details['mapping_source_admission']['selected_identity'], (0, 1, 10.))

    async def test_current_gt_boxes_reach_planner_and_remain_pinned(self):
        from robot_skill_stack.world.spatial_mapping.geometry import GeometryItem
        self.publish((GeometryItem(np.array([0.,0.,0.]), np.array([.3,.1,.1])),))
        self.backend.on_update = lambda backend: self.source.reset()
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        self.assertNotIn('mapping_source_admission', result.details)
        trace = self.strategy.last_plan_trace
        box, = trace['mapping'].obstacles.boxes
        floor, planned = trace['snapshot'].obstacles
        self.assertEqual(floor, support()[0])
        self.assertEqual((planned.position, planned.dimensions, planned.orientation),
                         (box.center, box.dimensions, (1.,0.,0.,0.)))
        self.assertEqual(trace['snapshot'].timestamp, 10.)
        self.floor.assert_called_once()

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
            self.floor.assert_not_called()


class FrozenExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setup_strategy(self, capture):
        backend, planner = Backend(), Planner()
        backend.robot.q[[0,8]]=.003
        planner.diagnostics['sdk_configuration_sha256'] = {
            'robot_description_path':load_enhanced_collision_model().descriptor_sha256}
        self.source = NS(settings=NS(source='rgbd', obstacle_representation='occupied'))
        factories=[]
        def factory(backend, **kwargs):factories.append(kwargs);return planner
        strategy = GlobalRrtStrategy(backend,collision_model='enhanced',
            mapping_source_provider=lambda: self.source, world_capture=capture, planner_factory=factory,
            action_factory=lambda **kw:NS(**kw))
        return backend,planner,strategy,factories

    async def test_mapping_publications_failure_and_reset_after_capture_cannot_refresh_active_world(self):
        calls=[]
        plane, domain, units = support()
        world = StaticWorldSnapshot((plane,), 10., units, '/Franka', (domain,))
        frozen_source=NS(generation=2,revision=7)
        def capture(*args,**kwargs):calls.append(1);return world,frozen_source
        backend,planner,strategy,factories=self.setup_strategy(capture)
        backend.on_update=lambda backend:(setattr(self.source,'generation',99),setattr(self.source,'healthy',False))
        result=await strategy.move_to_pose_async(Pose([.1,0.,0.],[1.,0.,0.,0.]))
        self.assertTrue(result.ok)
        self.assertEqual(len(calls),1)
        self.assertEqual(result.details['planning_source_captures'],1)
        self.assertEqual(result.details['active_world_obstacle_refreshes'],0)
        self.assertIs(strategy.last_plan_trace['snapshot'],world)
        self.assertIs(strategy.last_plan_trace['mapping'],frozen_source)
        self.assertTrue(planner.closed)

    async def test_source_failure_issues_no_arm_commands_or_planner_fallback(self):
        def capture(*args,**kwargs):raise PlanningFailure('planning_source_stale','Stale camera evidence')
        backend,planner,strategy,factories=self.setup_strategy(capture)
        result=await strategy.move_to_pose_async(Pose([.1,0.,0.],[1.,0.,0.,0.]))
        self.assertFalse(result.ok)
        self.assertEqual(result.details['failure_code'],'planning_source_stale')
        self.assertEqual(backend.robot.actions,[])
        self.assertEqual(factories,[])

    async def test_stop_during_source_acceptance_fails_before_creating_planner(self):
        state={}
        def capture(*args,**kwargs):
            state['backend'].playing=False
            return object(), NS()
        backend,planner,strategy,factories=self.setup_strategy(capture)
        state['backend']=backend
        result=await strategy.move_to_pose_async(Pose([.1,0.,0.],[1.,0.,0.,0.]))
        self.assertFalse(result.ok)
        self.assertEqual(result.details['failure_code'],'lifecycle_invalidated')
        self.assertEqual(backend.robot.actions,[])
        self.assertEqual(factories,[])

    async def test_stopped_or_closed_strategy_does_not_touch_source(self):
        for close in (False,True):
            with self.subTest(close=close):
                capture = Mock(side_effect=AssertionError('Invalid lifecycle must precede source access'))
                backend,planner,strategy,factories=self.setup_strategy(capture)
                if close:strategy.close()
                else:backend.playing=False
                result=await strategy.move_to_pose_async(Pose([.1,0.,0.],[1.,0.,0.,0.]))
                self.assertEqual(result.details['failure_code'],'lifecycle_invalidated')
                capture.assert_not_called()
                self.assertEqual(backend.robot.actions,[])
                self.assertEqual(factories,[])


if __name__=='__main__':unittest.main()
