"""Execution ownership, clocks, full-pose results and cleanup without Isaac."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.common.types import GripperState, Pose
from robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt import GlobalRrtStrategy
from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure
from robot_skill_stack.integrations.isaac.manipulation.motion.collision_model import load_franka_collision_model


ARM = tuple(f"panda_joint{i}" for i in range(1, 8))


class Robot:
    dof_names = ("panda_finger_joint1", *reversed(ARM), "panda_finger_joint2")
    prim_path = "/Franka"
    def __init__(self):
        self.q = np.zeros(9)
        self.qd = np.zeros(9)
        self.q[[0, 8]] = .003
        self.actions, self.follow = [], True

    def get_joint_positions(self):
        return self.q.copy()

    def get_world_pose(self):
        return np.zeros(3), np.array([1., 0, 0, 0])

    def get_joint_velocities(self):
        return self.qd.copy()

    def apply_action(self, action):
        self.actions.append(action)
        if self.follow:
            self.q[action.joint_indices] = action.joint_positions


class Backend:
    position_tolerance, orientation_tolerance = .025, .10
    max_motion_steps = 1000
    is_ready = True
    def __init__(self):
        self.robot = Robot()
        self.world = SimpleNamespace(current_time=1., current_time_step_index=60)
        self.playing, self.freeze, self.updates = True, False, 0
        self.world.is_playing = lambda: self.playing
        self.feedback = GripperState.FREE
        self.on_update, self.pose_error = None, 0.

    def gripper_feedback(self):
        return SimpleNamespace(state=self.feedback)

    async def _next_update(self):
        await asyncio.sleep(0)
        self.updates += 1
        if not self.freeze:
            self.world.current_time += .05
            self.world.current_time_step_index += 1
        if self.on_update:
            self.on_update(self)

    def get_end_effector_pose(self):
        return Pose([float(self.robot.q[1])+self.pose_error, 0, 0], [1., 0, 0, 0])

    @staticmethod
    def _quat_error(first, second):
        return 2.*np.arccos(np.clip(abs(np.dot(first, second)), -1., 1.))


class Planner:
    joint_names = ARM
    def __init__(self):
        self.closed, self.error, self.close_error = False, None, False
        self.no_motion, self.calls = False, []
        self.diagnostics = {"rrt_seconds": .01, "sdk_configuration_sha256": {
            "robot_description_path": load_franka_collision_model().descriptor_sha256}}
        self.trajectory = SimpleNamespace(get_joint_targets=lambda t: (np.full(7, .1*t), np.full(7, .1)))

    def plan(self, target, start, boxes, **kwargs):
        self.boxes = boxes
        self.calls.append((target, start.copy(), kwargs))
        if self.error:
            raise self.error
        duration = 0. if self.no_motion else 1.
        diagnostics = dict(self.diagnostics, already_at_goal=self.no_motion)
        return SimpleNamespace(joint_names=ARM, route=np.array([np.zeros(7), np.full(7, .1)]),
            trajectory=self.trajectory, duration=duration, diagnostics=diagnostics)

    def close(self):
        self.closed = True
        if self.close_error:
            raise RuntimeError("cleanup test failure")


class GlobalMotionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend, self.planner = Backend(), Planner()
        self.factory_calls = []
        self.source_calls = 0
        def factory(backend, **kwargs):
            self.factory_calls.append(kwargs)
            return self.planner
        from robot_skill_stack.world.spatial_mapping import SpatialMappingConfig
        view = SimpleNamespace(timestamp=1., evaluated_at=1., evidence_ttl=1., generation=0,
                               health={'fresh': True}, obstacles=SimpleNamespace(boxes=()))
        self.source = SimpleNamespace(settings=SpatialMappingConfig(), generation=0, snapshot=lambda: view)
        def resolve():
            self.source_calls += 1
            return self.source
        self.strategy = GlobalRrtStrategy(self.backend, planner_factory=factory, mapping_source_provider=resolve,
            action_factory=lambda **kwargs: SimpleNamespace(**kwargs))
        self.target = Pose([.1, 0, 0], [1., 0, 0, 0])

    async def test_plan_model_must_match_the_preloaded_finger_contract(self):
        for observed in (None, 'wrong-model'):
            with self.subTest(observed=observed):
                self.setUp()
                self.planner.diagnostics['sdk_configuration_sha256'] = dict(robot_description_path=observed)
                result = await self.strategy.move_to_pose_async(self.target)
                self.assertEqual(result.details['failure_code'], 'collision_model_invalid')
                self.assertEqual(self.backend.robot.actions, [])
                self.assertTrue(self.planner.closed)

    async def test_finger_range_is_checked_before_source_selection(self):
        self.backend.robot.q[0] = .04
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'unsupported_gripper_configuration')
        self.assertEqual(self.source_calls, 0)
        self.assertEqual(self.factory_calls, [])
        self.assertEqual(self.backend.robot.actions, [])

    async def test_fingers_changed_during_planning_reject_before_commands(self):
        original = self.planner.plan
        def changed(*args, **kwargs):
            plan = original(*args, **kwargs)
            self.backend.robot.q[8] = .006
            return plan
        self.planner.plan = changed
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'unsupported_gripper_configuration')
        self.assertEqual(self.backend.robot.actions, [])
        self.assertTrue(self.planner.closed)

    async def test_gripper_change_during_execution_stops_at_measured_arm(self):
        for stalled in (False, True):
            with self.subTest(stalled=stalled):
                self.setUp()
                self.backend.freeze = stalled
                measured = []
                def changed(backend):
                    backend.robot.q[0] = .007
                    backend.robot.q[1:8] += .007
                    measured.append(backend.robot.q[list(reversed(range(1, 8)))].copy())
                self.backend.on_update = changed
                result = await self.strategy.move_to_pose_async(self.target)
                self.assertEqual(result.details['failure_code'], 'unsupported_gripper_configuration')
                self.assertEqual(len(self.backend.robot.actions), 2)
                np.testing.assert_array_equal(self.backend.robot.actions[-1].joint_positions, measured[0])
                self.assertTrue(np.all(self.backend.robot.actions[-1].joint_velocities == 0.))
                self.assertTrue(self.planner.closed)
                self.assertIn('measured arm', result.details['final_hold_mode'])

    async def test_trajectory_is_sampled_only_for_physics_feedback_and_preserves_gripper(self):
        start = self.backend.world.current_time
        stamps = []
        targets = self.planner.trajectory.get_joint_targets
        def sample(stamp):
            self.assertEqual(stamp, min(self.backend.world.current_time - start, 1.))
            stamps.append(stamp)
            return targets(stamp)
        self.planner.trajectory.get_joint_targets = sample
        model = load_franka_collision_model()
        with patch('robot_skill_stack.integrations.isaac.manipulation.motion.global_rrt.load_franka_collision_model',
                   return_value=model) as load:
            result = await self.strategy.move_to_pose_async(self.target)
        load.assert_called_once_with()
        self.assertTrue(result.ok, result.message)
        self.assertEqual(self.source_calls, 1)
        self.assertIs(self.factory_calls[0]['model'], model)
        self.assertEqual(self.factory_calls, [dict(model=model, seed=123456, max_iterations=10000)])
        self.assertTrue(self.planner.closed)
        self.assertTrue(result.details["final_hold"])
        self.assertTrue(np.array_equal(self.backend.robot.q[[0, 8]], [.003, .003]))
        for action in self.backend.robot.actions:
            self.assertEqual(tuple(action.joint_indices), (7, 6, 5, 4, 3, 2, 1))
        # The final feedback sample confirms settling. Only the cleanup hold follows it.
        commands = self.backend.robot.actions[:-1]
        self.assertEqual(len(stamps), self.backend.updates + 1)
        self.assertEqual(result.details["commanded_updates"], len(commands))
        for stamp, action in zip(stamps[:-1], commands, strict=True):
            q, qd = targets(stamp)
            np.testing.assert_array_equal(action.joint_positions, q)
            np.testing.assert_array_equal(action.joint_velocities, qd if stamp < 1. else np.zeros(7))
        self.assertTrue(np.all(self.backend.robot.actions[-1].joint_velocities == 0))
        self.assertTrue(np.allclose(self.backend.robot.actions[-1].joint_positions, .1))
        self.assertAlmostEqual(result.details["execution_sim_seconds"], 1.35)
        self.assertEqual(self.planner.calls[0][0].orientation.tolist(), [1., 0, 0, 0])

    async def test_preview_is_optional_and_cannot_change_commands(self):
        expected = None
        for mode in ('disabled', 'enabled', 'closed', 'sampling_failure', 'viewer_failure'):
            with self.subTest(mode=mode):
                self.setUp()
                def sample(plan):
                    self.assertFalse(self.backend.robot.actions)
                    if mode == 'sampling_failure':
                        raise ValueError('bad FK')
                    return np.zeros((2, 3))

                self.planner.preview_positions = Mock(side_effect=sample)
                def publish(view, sample_positions):
                    self.assertIs(view, self.source.snapshot())
                    sample_positions()
                    if mode == 'viewer_failure':
                        raise OSError('closed')

                if mode != 'disabled':
                    self.strategy.begin_path_preview = lambda: None if mode == 'closed' else publish
                if mode.endswith('failure'):
                    with self.assertLogs(level='ERROR'):
                        result = await self.strategy.move_to_pose_async(self.target)
                else:
                    result = await self.strategy.move_to_pose_async(self.target)
                self.assertTrue(result.ok, result.message)
                self.assertEqual(len(self.planner.calls), 1)
                self.assertEqual(self.planner.preview_positions.call_count, int(mode not in ('disabled', 'closed')))
                actions = [(a.joint_indices, a.joint_positions, a.joint_velocities) for a in self.backend.robot.actions]
                if expected is None:
                    expected = actions
                else:
                    np.testing.assert_array_equal(actions, expected)

    async def test_preview_begins_on_request_but_only_publishes_after_start_and_pose_checks(self):
        publish = Mock()
        self.strategy.begin_path_preview = Mock(return_value=publish)
        self.planner.no_motion = True
        self.planner.preview_positions = Mock(return_value=np.zeros((1, 3)))
        result = await self.strategy.move_to_pose_async(self.backend.get_end_effector_pose())
        self.assertTrue(result.ok, result.message)
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(self.backend.robot.actions, [])

        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'final_pose_failure')
        plan = self.planner.plan
        def change_start(*args, **kwargs):
            result = plan(*args, **kwargs)
            self.backend.robot.q[2] += .02
            return result
        self.planner.plan = change_start
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'start_changed')
        self.assertEqual(self.strategy.begin_path_preview.call_count, 3)
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(self.backend.robot.actions, [])

    async def test_execution_failure_keeps_planned_path_until_next_rejected_request(self):
        from robot_skill_stack.visualization.config import MappingOptions, MotionOptions, VisualizationConfig
        from robot_skill_stack.visualization.runtime import Showcase

        self.source.snapshot().revision = 1
        config = VisualizationConfig(enabled=True, motion=MotionOptions(True),
                                     mapping=MappingOptions(False, False, False))
        viewer = Mock(active=True)
        ui = Showcase(config, 'ground_truth', (), {'mapping': viewer})
        self.strategy.begin_path_preview = lambda: ui.begin_path(self.source)
        xyz = np.array([[0., 0., 0.], self.target.position])
        self.planner.preview_positions = Mock(return_value=xyz)
        self.backend.robot.follow = False
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'final_pose_failure')
        np.testing.assert_array_equal(viewer.offer.call_args.args[0]()["path"]["xyz"], xyz)

        self.planner.error = PlanningFailure('invalid_goal', 'goal in collision')
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'invalid_goal')
        self.assertIsNone(viewer.offer.call_args.args[0]()["path"])
        self.planner.preview_positions.assert_called_once()

    async def test_payload_or_uncertain_grasp_rejected_without_planning(self):
        for state in (GripperState.HELD, GripperState.UNCERTAIN):
            self.backend.feedback = state
            result = await self.strategy.move_to_pose_async(self.target)
            self.assertEqual(result.details["failure_code"], "unsupported_payload")
        self.assertEqual(self.factory_calls, [])
        self.assertEqual(self.backend.robot.actions, [])

    async def test_planning_failures_never_apply_an_arm_command(self):
        for code in ("invalid_start", "invalid_goal", "ik_failed", "search_exhausted", "trajectory_failed"):
            self.planner.error = PlanningFailure(code, "deliberate rejection")
            result = await self.strategy.move_to_pose_async(self.target)
            self.assertFalse(result.ok)
            self.assertEqual(result.details["failure_code"], code)
            self.assertGreaterEqual(result.details["planning_and_validation_wall_seconds"], 0.)
            self.assertEqual(result.details["commanded_updates"], 0)
            self.assertFalse(result.details["final_hold"])
            self.assertTrue(self.planner.closed)
        self.assertEqual(self.backend.robot.actions, [])

    async def test_cancellation_propagates_and_holds_last_arm_target(self):
        task = asyncio.create_task(self.strategy.move_to_pose_async(self.target))
        await asyncio.sleep(0)
        self.assertTrue(self.backend.robot.actions)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.strategy.diagnostics["state"], "cancelled")
        self.assertEqual(self.strategy.diagnostics["commanded_updates"], 1)
        self.assertEqual(len(self.backend.robot.actions), 2)
        self.assertTrue(self.planner.closed)
        self.assertTrue(np.all(self.backend.robot.actions[-1].joint_velocities == 0))

    async def test_stop_reset_or_handle_invalidation_prevents_stale_hold(self):
        for mode in ("stop", "reset", "handle"):
            with self.subTest(mode=mode):
                self.setUp()
                def invalidate(backend):
                    if mode == "stop":
                        backend.playing = False
                    elif mode == "reset":
                        backend.world.current_time, backend.world.current_time_step_index = 0., 0
                    else:
                        backend.is_ready = False
                self.backend.on_update = invalidate
                result = await self.strategy.move_to_pose_async(self.target)
                self.assertEqual(result.details["failure_code"], "lifecycle_invalidated")
                self.assertFalse(result.details["final_hold"])
                self.assertEqual(len(self.backend.robot.actions), 1)
                self.assertTrue(self.planner.closed)

    async def test_success_waits_for_measured_velocity_within_original_settle_window(self):
        self.backend.robot.qd[1:8] = .011
        def settle(backend):
            if backend.world.current_time >= 2.5:
                backend.robot.qd[1:8] = .01
        self.backend.on_update = settle
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertTrue(result.ok, result.message)
        self.assertAlmostEqual(result.details['execution_sim_seconds'], 1.85)
        self.assertEqual(result.details['measured_arm_velocity_rad_s'], .01)
        self.assertEqual(self.strategy.settle_seconds, 3.)

    async def test_pose_reach_with_persistent_velocity_cannot_report_success(self):
        self.backend.robot.qd[1:8] = .2
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertFalse(result.ok)
        self.assertEqual(result.details['failure_code'], 'final_pose_failure')
        self.assertGreater(result.details['measured_arm_velocity_rad_s'], .01)
        self.assertTrue(result.details['final_hold'])

    async def test_close_during_execution_holds_once_and_prevents_stale_commands(self):
        self.backend.on_update = lambda backend: self.strategy.close()
        result = await self.strategy.move_to_pose_async(self.target)
        self.assertEqual(result.details['failure_code'], 'lifecycle_invalidated')
        self.assertFalse(result.details['final_hold'])
        self.assertTrue(self.planner.closed)
        self.strategy.close()
        self.assertEqual(len(self.backend.robot.actions), 2)
        np.testing.assert_array_equal(self.backend.robot.actions[-1].joint_velocities, np.zeros(7))


if __name__ == "__main__":
    unittest.main()
