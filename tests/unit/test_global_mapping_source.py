"""Global GT requests pin the worker's prepared boxes through execution."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt import GlobalRrtStrategy
from tests.unit.test_global_motion_strategy import Backend, Planner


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
