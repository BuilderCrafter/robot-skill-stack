"""Pre-execution failures and actual joint-space contracts without Isaac imports."""
from pathlib import Path
from dataclasses import replace
import hashlib
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from robot_skill_stack.common.rotations import quat_matrix
from robot_skill_stack.common.types import Pose
from robot_skill_stack.integrations.isaac.manipulation.motion.lula_global import LulaGlobalPlanner, adjacent_self_collision_pairs
from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure
from robot_skill_stack.integrations.isaac.manipulation.motion.collision_model import load_franka_collision_model
from robot_skill_stack.world.spatial_mapping import ObstacleBox
from tests.support.global_native import sample_trajectory


NAMES = tuple(f'panda_joint{i}' for i in range(1, 8))


class PlannerFixture:
    def __init__(self, folder, *, collision=None, self_pairs=(), ik_success=True, orientation_ok=True,
                 search_success=True, trajectory_collision=False, wrong_order=False, smoothed_collision=False,
                 changed_endpoint=False):
        self.events = []
        self.urdf = Path(folder)/'robot.urdf'
        self.urdf.write_text('<robot><link name="base"/><link name="arm"/><link name="tool"/>'
            '<joint name="j" type="revolute"><parent link="base"/><child link="arm"/></joint>'
            '<joint name="w" type="fixed"><parent link="arm"/><child link="tool"/></joint></robot>')
        events = self.events
        target_q = np.zeros(7);target_q[0] = .2
        model = NS(default_c_space_configuration=lambda: np.zeros(7))

        class World:
            def add_world_view(self):return object()
            def add_obstacle(self, obstacle, pose):
                events.append(('obstacle', obstacle, pose));return len(events)
            def remove_obstacle(self, handle):events.append(('remove',handle))

        class RRT:
            _meters_per_unit = 1.
            def __init__(self, **config):
                events.append(('rrt_config', config))
                self._world, self._robot_description = World(), model
                self._rrt = NS(set_param=lambda name,value: events.append(('native_param',name,value)) or True,
                    update_world_view=lambda: events.append(('world_update',)))
            def get_active_joints(self):return list(NAMES)
            def set_robot_base_pose(self, position, orientation):events.append(('rrt_base',position.copy(),orientation.copy()))
            def set_max_iterations(self, count):events.append(('iterations',count))
            def set_random_seed(self, seed):events.append(('wrapper_seed',seed))
            def set_cspace_target(self, q):self.goal = q.copy();events.append(('cspace_goal',q.copy()))
            def compute_path(self, q, watched):
                events.append(('rrt_call',q.copy(),watched.copy()))
                return np.array([q,self.goal]) if search_success else None

        class Kinematics:
            def __init__(self, **config):events.append(('kinematics_config', config))
            def get_joint_names(self):return tuple(reversed(NAMES)) if wrong_order else NAMES
            def set_robot_base_pose(self, *args):pass
            def get_cspace_position_limits(self):return np.full(7,-1.),np.full(7,1.)
            def get_cspace_velocity_limits(self):return np.ones(7)
            def get_cspace_acceleration_limits(self):return np.ones(7)
            def get_cspace_jerk_limits(self):return np.ones(7)
            def set_default_cspace_seeds(self, values):pass
            def compute_inverse_kinematics(self, frame, p, orientation, **kwargs):
                events.append(('ik',frame,p.copy(),orientation.copy(),kwargs));return target_q.copy(),ik_success
            def compute_forward_kinematics(self, frame, q):
                if frame == 'panda_link0': return np.zeros(3), np.eye(3)
                return np.array([.3+q[0],0,.4]), np.eye(3) if orientation_ok else quat_matrix([0,1,0,0])

        class Trajectory:
            start_time,end_time = 0.,2.
            def __init__(self):self.trajectory = self
            def get_joint_targets(self,t):
                q=target_q*(t/2.)
                if changed_endpoint:q[0]*=1.5
                if smoothed_collision:q[1]=.2*np.sin(np.pi*t/2.)
                return q,target_q/2.
            def eval(self,t,derivative):return np.zeros(7)

        class Generator:
            def __init__(self, **kwargs):events.append(('generator_config', kwargs))
            def get_active_joints(self):return NAMES
            def compute_c_space_trajectory(self,route):
                events.append(('trajectory',route.copy()))
                return Trajectory()

        self.sphere_positions = np.array([[0., 0., .1]])
        fixture = self
        class Inspector:
            def update_world_view(self):pass
            def in_collision_with_obstacle(self,q):
                if trajectory_collision and .08 < q[0] < .12:return True
                if smoothed_collision and q[1]>.1:return True
                return bool(collision(q)) if collision else False
            def frames_in_self_collision(self,q):return self_pairs
            def collision_sphere_positions(self,q):return fixture.sphere_positions
            def collision_sphere_radii(self):return [.01]

        class Obstacle:
            Type=NS(CUBE='cube')
            Attribute=NS(SIDE_LENGTHS='dimensions')
            def __init__(self,kind):self.kind,self.attributes=kind,{}
            def set_attribute(self,name,value):self.attributes[name]=value

        lula = NS(create_robot_world_inspector=lambda robot,view:Inspector(), Obstacle=Obstacle,
            create_obstacle=lambda kind:Obstacle(kind), Rotation3=lambda rot:rot,
            Pose3=lambda rot,trans:NS(rotation=rot,translation=trans))
        self.sdk=NS(lula=lula,RRT=RRT,Kinematics=Kinematics,Generator=Generator,
            load_config=lambda *args:dict(robot_description_path=str(self.urdf),urdf_path=str(self.urdf),
                rrt_config_path=str(self.urdf),end_effector_frame_name='right_gripper'))
        self.backend = NS(robot=NS(get_world_pose=lambda: (np.zeros(3), np.array([1, 0, 0, 0])),
            dof_names=(*NAMES, 'panda_finger_joint1', 'panda_finger_joint2'),
            get_joint_positions=lambda: np.array([0.] * 7 + [.003, .003])), end_effector_frame='right_gripper')
        self.model = replace(load_franka_collision_model(),
            urdf_sha256=hashlib.sha256(self.urdf.read_bytes()).hexdigest())
        self.boxes=()
        self.target=Pose([.5,0,.4],[1,0,0,0])


class LulaGlobalTests(unittest.TestCase):
    def fixture(self, **kwargs):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup)
        return PlannerFixture(temporary.name,**kwargs)

    def planner(self, fixture):
        planner = LulaGlobalPlanner(fixture.backend, model=fixture.model, seed=17, max_iterations=500, _sdk=fixture.sdk)
        self.addCleanup(planner.close)
        return planner

    def plan(self, fixture):
        planner = self.planner(fixture)
        return planner, planner.plan(fixture.target, np.zeros(7), fixture.boxes, .025, .1)

    def test_description_is_shared_by_search_ik_and_trajectory_validator(self):
        fixture = self.fixture()
        _, result = self.plan(fixture)
        model = fixture.model
        configs = [row[1] for row in fixture.events if row[0] in ('rrt_config', 'kinematics_config', 'generator_config')]
        self.assertEqual(len(configs), 3)
        for config in configs:
            self.assertEqual(config['robot_description_path'], str(model.descriptor_path))
            self.assertEqual(config['urdf_path'], str(fixture.urdf))
        self.assertEqual(result.diagnostics['sdk_configuration_sha256'], dict(
            robot_description_path=model.descriptor_sha256, urdf_path=model.urdf_sha256, rrt_config_path=model.urdf_sha256))
        self.assertEqual(result.diagnostics['collision_model_metadata_sha256'], model.metadata_sha256)
        self.assertTrue(result.diagnostics['base_geometry_preflight']['all_configurations'])

    def test_base_preflight_rejects_possible_collision_before_ik_or_search(self):
        fixture = self.fixture()
        fixture.boxes = (ObstacleBox('near_base', fixture.model.base_center, (.02,.02,.02), 10.),)
        with self.assertRaises(PlanningFailure) as caught:
            self.plan(fixture)
        self.assertEqual(caught.exception.code, 'base_geometry_rejected')
        self.assertEqual(caught.exception.details['base_preflight'][-1]['id'], 'near_base')
        self.assertFalse(any(row[0] in ('ik', 'rrt_call', 'trajectory') for row in fixture.events))

    def test_preserves_joint_route_full_pose_and_native_seed(self):
        fixture=self.fixture();planner,result=self.plan(fixture)
        self.assertEqual(result.joint_names,NAMES)
        np.testing.assert_array_equal(result.route[0],np.zeros(7))
        self.assertIn(('native_param','seed',17),fixture.events)
        ik=next(row for row in fixture.events if row[0]=='ik')
        np.testing.assert_array_equal(ik[3],[1,0,0,0])
        self.assertEqual(result.diagnostics['rrt_waypoints'], 2)
        self.assertEqual(result.diagnostics['route_validation_samples'], 21)
        self.assertEqual(result.diagnostics['selected_ik_index'], 0)
        self.assertEqual(result.diagnostics['ik_candidates_attempted'],1)
        np.testing.assert_array_equal(result.velocity_limits, np.ones(7))
        times, positions = sample_trajectory(result)
        np.testing.assert_array_equal(times, np.linspace(0., 2., 481))
        np.testing.assert_allclose(positions, np.outer(times / 2., result.route[-1]))
        self.assertEqual(result.diagnostics['trajectory_validation_samples'], len(times))

    def test_preview_samples_accepted_timed_curve_in_world_meters(self):
        fixture = self.fixture()
        sdk = fixture.sdk
        # Simulate the SDK's world-stage FK with a rotated base and centimeter stage units.
        base = np.array([10., 20., 0.])
        orientation = np.array([np.sqrt(.5), 0., 0., np.sqrt(.5)])
        fixture.backend.robot.get_world_pose = lambda: (base, orientation)
        sdk.RRT._meters_per_unit = .01
        order = tuple(reversed(NAMES))
        sdk.RRT.get_active_joints = sdk.Generator.get_active_joints = sdk.Kinematics.get_joint_names = lambda self: order
        calls = []

        def set_base(solver, p, quat):
            solver.base, solver.rotation = p.copy(), quat_matrix(quat)

        def fk(solver, frame, q):
            if frame == fixture.model.base_link:
                return solver.base, solver.rotation
            calls.append((frame, q.copy()))
            local = np.array([.3 + q[0], q[1], .4])
            return solver.base + solver.rotation @ local / .01, np.eye(3)

        sdk.Kinematics.set_robot_base_pose = set_base
        sdk.Kinematics.compute_forward_kinematics = fk
        generate = sdk.Generator.compute_c_space_trajectory

        def curved_trajectory(generator, route):
            trajectory = generate(generator, route)
            trajectory.start_time, trajectory.end_time = 4., 6.
            targets = trajectory.get_joint_targets

            def sample(t):
                q, qd = targets(t - 4.)
                q[1] = .04 * np.sin(np.pi * (t - 4.) / 2.)
                return q, qd

            trajectory.get_joint_targets = sample
            return trajectory

        sdk.Generator.compute_c_space_trajectory = curved_trajectory
        fixture.target = Pose([10., 70., 40.], [1., 0., 0., 0.])
        planner, plan = self.plan(fixture)
        self.assertEqual(plan.joint_names, order)
        calls.clear()
        points = planner.preview_positions(plan)
        phase = np.linspace(0., 1., 64)
        expected = np.column_stack((.1 - .04 * np.sin(np.pi * phase), .5 + .2 * phase, np.full(64, .4)))
        np.testing.assert_allclose(points, expected)
        self.assertEqual([frame for frame, q in calls], [fixture.backend.end_effector_frame] * 64)
        self.assertEqual(sum(event[0] == 'kinematics_config' for event in fixture.events), 1)
        self.assertEqual(sum(event[0] == 'rrt_call' for event in fixture.events), 1)

        at_goal = planner.plan(Pose([10., 50., 40.], [1., 0., 0., 0.]), np.zeros(7), (), .025, .1)
        self.assertIsNone(at_goal.trajectory)
        np.testing.assert_allclose(planner.preview_positions(at_goal), expected[:1])

    def test_colliding_start_never_searches_or_generates_trajectory(self):
        fixture=self.fixture(collision=lambda q:True)
        with self.assertRaises(PlanningFailure) as caught:self.plan(fixture)
        self.assertEqual(caught.exception.code,'invalid_start')
        self.assertFalse(any(row[0] in ('rrt_call','trajectory') for row in fixture.events))

    def test_exhausted_search_has_no_direct_or_trajectory_fallback(self):
        fixture=self.fixture(search_success=False)
        planner = self.planner(fixture)
        start = np.array([.8, -.8, .8, 0., 0., 0., 0.])
        with self.assertRaises(PlanningFailure) as caught:
            planner.plan(fixture.target, start, fixture.boxes, .025, .1)
        self.assertEqual(caught.exception.code,'search_exhausted')
        self.assertFalse(any(row[0]=='trajectory' for row in fixture.events))
        diagnostics=planner.diagnostics
        self.assertEqual(diagnostics['state'],'failed')
        seeds = [row[4]['warm_start'] for row in fixture.events if row[0] == 'ik']
        np.testing.assert_allclose(seeds, [start, np.zeros(7), [1., -1., 1., 0., 0., 0., 0.],
                                           [.2, -.5, .4, 0., 0., 0., 0.]])
        self.assertEqual(diagnostics['ik_candidates_attempted'], 4)
        self.assertGreater(diagnostics['rrt_seconds'],0.)

    def test_midsegment_collision_is_rejected_before_trajectory_generation(self):
        fixture=self.fixture(trajectory_collision=True)
        with self.assertRaises(PlanningFailure) as caught:self.plan(fixture)
        self.assertEqual(caught.exception.code,'route_invalid')
        self.assertFalse(any(row[0]=='trajectory' for row in fixture.events))

    def test_safe_rrt_waypoints_do_not_authorize_colliding_smoothed_trajectory(self):
        fixture=self.fixture(smoothed_collision=True)
        with self.assertRaises(PlanningFailure) as caught:self.plan(fixture)
        self.assertEqual(caught.exception.code,'trajectory_failed')
        self.assertTrue(any(row[0]=='trajectory' for row in fixture.events))

    def test_trajectory_must_preserve_validated_rrt_and_ik_endpoints(self):
        fixture=self.fixture(changed_endpoint=True)
        with self.assertRaises(PlanningFailure) as caught:self.plan(fixture)
        self.assertEqual(caught.exception.code,'trajectory_failed')
        self.assertIn('endpoints',str(caught.exception))

    def test_self_mask_is_from_urdf_adjacency_not_current_collisions(self):
        fixture=self.fixture(self_pairs=[('base','tool')]);self.plan(fixture)
        pairs=adjacent_self_collision_pairs(fixture.urdf)
        self.assertIn(frozenset(('base','tool')),pairs)
        fixture=self.fixture(self_pairs=[('base','unknown_link')])
        with self.assertRaises(PlanningFailure) as caught:self.plan(fixture)
        self.assertEqual(caught.exception.code,'invalid_start')

    def test_native_world_registration_uses_robot_base_coordinates(self):
        fixture = self.fixture()
        fixture.sdk.RRT._meters_per_unit = .01
        orientation = np.array([np.sqrt(.5), np.sqrt(.5), 0., 0.])
        base = np.array([1., 2., .3])
        fixture.backend.robot.get_world_pose = lambda: (base * 100., orientation)
        box = ObstacleBox('mapped', (1.5, 2.25, .4), (.1, .2, .3), 10., (np.sqrt(.5), 0., 0., np.sqrt(.5)))
        fixture.boxes = (box,)
        self.plan(fixture)
        floor, mapped = [row for row in fixture.events if row[0] == 'obstacle']
        inverse = quat_matrix(orientation).T
        np.testing.assert_allclose(floor[1].attributes['dimensions'], (50., 50., 50.))
        np.testing.assert_allclose(floor[2].translation, inverse @ [0., 0., -25.3])
        np.testing.assert_allclose(floor[2].rotation, inverse)
        np.testing.assert_allclose(mapped[1].attributes['dimensions'], box.dimensions)
        np.testing.assert_allclose(mapped[2].translation, inverse @ (box.center - base))
        np.testing.assert_allclose(mapped[2].rotation, inverse @ quat_matrix(box.orientation))

    def test_sphere_leaving_slab_coverage_is_rejected_before_search(self):
        for center in ([24.995, 0., .1], [0., 0., -49.995]):
            fixture = self.fixture()
            fixture.sphere_positions = np.array([center])
            with self.assertRaisesRegex(PlanningFailure, 'finite floor domain'):
                self.plan(fixture)
            self.assertFalse(any(row[0] == 'rrt_call' for row in fixture.events))

if __name__=='__main__':unittest.main()
