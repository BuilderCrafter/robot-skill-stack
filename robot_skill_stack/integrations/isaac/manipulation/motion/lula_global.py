"""Small installed-Isaac-5.1 adapter for frozen-world, seven-joint planning.

All SDK calls belong to the caller's Kit thread. This module imports without
Isaac; the SDK is loaded only for an explicitly selected global request.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import hashlib
from itertools import combinations
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike

from robot_skill_stack.common.rotations import quat_matrix
from robot_skill_stack.common.types import Pose
from robot_skill_stack.manipulation.motion.joint_route import (
    PlanningFailure, check_joint_limits, interpolate_route, route_array,
)
from .collision_model import EnhancedCollisionModel, load_enhanced_collision_model, validate_model_selection

if TYPE_CHECKING:
    from isaacsim.robot_motion.motion_generation.lula import RRT, LulaCSpaceTrajectoryGenerator, LulaTrajectory
    from ..franka_backend import IsaacFrankaBackend
    from .static_world import StaticWorldSnapshot


def _validated_quaternion(quaternion: ArrayLike) -> np.ndarray:
    """Keep Lula's stricter minimum-norm admission before shared conversion."""
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('A finite nonzero wxyz orientation is required')
    return q


def orientation_error(first: ArrayLike, second: ArrayLike) -> float:
    """Angle in radians between two rotation matrices."""
    relative = np.asarray(first).T @ np.asarray(second)
    return float(np.arccos(np.clip((np.trace(relative)-1.)/2., -1., 1.)))


def adjacent_self_collision_pairs(urdf_path: str | Path) -> frozenset[frozenset[str]]:
    """Exclude links in the same rigid group or one movable joint apart."""
    document = ET.parse(urdf_path).getroot()
    links = [element.attrib['name'] for element in document.findall('link')]
    parent = {name: name for name in links}

    def root(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    joints = []
    for element in document.findall('joint'):
        parent_link = element.find('parent').attrib['link']
        child_link = element.find('child').attrib['link']
        if element.attrib.get('type') == 'fixed':
            parent[root(parent_link)] = root(child_link)
        else:
            joints.append((parent_link, child_link))
    neighbors = {frozenset((root(first), root(second))) for first, second in joints}
    return frozenset(frozenset((first, second)) for first, second in combinations(links, 2)
                     if root(first) == root(second) or frozenset((root(first), root(second))) in neighbors)


@dataclass(frozen=True)
class LulaPlanResult:
    """Validated route in RRT joint order. The physical evaluator uses the velocity limits."""
    joint_names: tuple[str, ...]
    route: np.ndarray
    trajectory: LulaTrajectory | None
    duration: float
    velocity_limits: np.ndarray
    diagnostics: dict[str, object]


def _load_sdk() -> SimpleNamespace:
    import lula
    from isaacsim.robot_motion.motion_generation import (
        LulaKinematicsSolver, LulaCSpaceTrajectoryGenerator, interface_config_loader,
    )
    from isaacsim.robot_motion.motion_generation.lula import RRT
    return SimpleNamespace(lula=lula, RRT=RRT, Kinematics=LulaKinematicsSolver,
        Generator=LulaCSpaceTrajectoryGenerator,
        load_config=interface_config_loader.load_supported_path_planner_config)


@contextmanager
def _time_stage(totals: dict, stage: str, attempt: dict | None = None) -> Iterator[None]:
    """Accumulate stage time on exit, including a failed SDK call."""
    started = time.perf_counter()
    try:
        yield
    finally:
        key = f'{stage}_seconds'
        elapsed = time.perf_counter() - started
        totals[key] += elapsed
        if attempt is not None:
            attempt[key] = elapsed


class LulaGlobalPlanner:
    """One bounded IK/RRT/trajectory transaction against a frozen scene.

    Stock retains 55 arm/hand spheres and nominal .025 m fingers. The opt-in
    project description includes a guarded finger-range envelope. Native RRT
    uses its own collision policy. The explicit inspector applies the URDF
    adjacency mask and any certified finger-pair exclusion.
    """
    def __init__(self, backend: IsaacFrankaBackend, *, seed: int = 123456, max_iterations: int = 10000,
                 collision_model: str = 'stock', _sdk: SimpleNamespace | None = None) -> None:
        if type(seed) is not int or seed <= 0:
            raise ValueError('RRT seed must be a positive integer')
        if type(max_iterations) is not int or not 1 <= max_iterations <= 50000:
            raise ValueError('RRT max_iterations must be from 1 through 50000')
        self.backend, self.seed, self.max_iterations = backend, seed, max_iterations
        self.collision_model = validate_model_selection(collision_model)
        self._collision_model: EnhancedCollisionModel | None = None
        self._sdk, self._owner, self._closed = _sdk, threading.get_ident(), False
        self._planner: RRT | None = None
        self._generator: LulaCSpaceTrajectoryGenerator | None = None
        self._inspector = None
        self._handles: list[object] = []
        self._last_diagnostics: dict = {}
        self._config: dict | None = None

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError('Global Lula calls must stay on the owning Kit thread')
        if self._closed:
            raise PlanningFailure('planner_closed', 'Global planner is closed')

    @property
    def diagnostics(self) -> dict[str, object]:
        return dict(self._last_diagnostics)

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Actual RRT ordering, available before reading articulation positions."""
        self._assert_owner()
        self._sdk = self._sdk or _load_sdk()
        if self._config is None:
            config = dict(self._sdk.load_config('Franka', 'RRT'))
            if self.collision_model == 'enhanced':
                self._collision_model = load_enhanced_collision_model()
                if hashlib.sha256(Path(config['urdf_path']).read_bytes()).hexdigest() != self._collision_model.urdf_sha256:
                    raise PlanningFailure('collision_model_invalid', 'Installed URDF differs from enhanced-model certification')
                config['robot_description_path'] = str(self._collision_model.descriptor_path)
            self._config = config
        if self._planner is None:
            self._planner = self._sdk.RRT(**self._config)
        names = tuple(self._planner.get_active_joints())
        if set(names) != {f'panda_joint{i}' for i in range(1, 8)} or len(names) != 7:
            raise PlanningFailure('joint_mapping_failed', 'Installed Franka RRT must expose seven distinct arm joints')
        return names

    def clear(self) -> None:
        self._assert_owner()
        errors = []
        for handle in self._handles:
            try:
                self._planner._world.remove_obstacle(handle)
            except Exception as error:
                errors.append(error)
        self._handles.clear()
        self._inspector = self._generator = self._planner = None
        if errors:
            raise RuntimeError('Failed removing global collision registrations: '+
                               '; '.join(map(str, errors))) from errors[0]

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.clear()
        finally:
            self._closed = True

    def _register(self, snapshot: StaticWorldSnapshot, base_position: np.ndarray, base_rotation: np.ndarray) -> None:
        """Transform obstacle poses from world meters into the robot base and refresh both Lula views."""
        lula, world = self._sdk.lula, self._planner._world
        for item in snapshot.obstacles:
            if item.kind == 'cuboid':
                obstacle = lula.create_obstacle(lula.Obstacle.Type.CUBE)
                obstacle.set_attribute(lula.Obstacle.Attribute.SIDE_LENGTHS, np.asarray(item.dimensions, float))
            elif item.kind in ('sphere', 'capsule'):
                kind = lula.Obstacle.Type.SPHERE if item.kind == 'sphere' else lula.Obstacle.Type.CYLINDER
                obstacle = lula.create_obstacle(kind)
                obstacle.set_attribute(lula.Obstacle.Attribute.RADIUS, float(item.radius))
                if item.kind == 'capsule':
                    obstacle.set_attribute(lula.Obstacle.Attribute.HEIGHT, float(item.height))
            else:
                raise PlanningFailure('unsupported_geometry', 'Unsupported static collision primitive',
                                      {'path': item.path, 'kind': item.kind})
            translation = base_rotation.T @ (np.asarray(item.position) - base_position)
            rotation = base_rotation.T @ quat_matrix(_validated_quaternion(item.orientation))
            self._handles.append(world.add_obstacle(obstacle, lula.Pose3(lula.Rotation3(rotation), translation)))
        self._planner._rrt.update_world_view()
        self._inspector = lula.create_robot_world_inspector(
            self._planner._robot_description, world.add_world_view())
        self._inspector.update_world_view()

    def _configuration(self, q: np.ndarray, label: str, *, snapshot: StaticWorldSnapshot,
                       base_position: np.ndarray, base_rotation: np.ndarray,
                       excluded_pairs: frozenset[frozenset[str]]) -> None:
        """Check the frozen world, unmasked self collisions and world-frame plane domains."""
        if self._inspector.in_collision_with_obstacle(q):
            raise PlanningFailure(label, 'Configuration intersects the frozen planning world')
        pairs = self._inspector.frames_in_self_collision(q)
        unmasked = [tuple(pair) for pair in pairs if frozenset(pair) not in excluded_pairs]
        if unmasked:
            raise PlanningFailure(label, 'Configuration has non-adjacent self collision', {'pairs': unmasked})
        base_centers = np.asarray(self._inspector.collision_sphere_positions(q))
        world_centers = base_centers @ base_rotation.T + base_position
        try:
            snapshot.assert_within_domains(world_centers, self._inspector.collision_sphere_radii())
        except ValueError as error:
            raise PlanningFailure('unsupported_geometry', str(error)) from error

    @staticmethod
    def _validate_route(route: np.ndarray, start_q: np.ndarray, goal_q: np.ndarray,
                        lower: np.ndarray, upper: np.ndarray, check_configuration: Callable[[np.ndarray, str], None]) -> int:
        """Check the RRT endpoints and sample every linear segment at most .01 rad apart."""
        if np.max(np.abs(route[0] - start_q)) > 1e-6 or np.max(np.abs(route[-1] - goal_q)) > 1e-6:
            raise PlanningFailure('route_invalid', 'RRT route endpoints differ from the validated joint states')
        check_joint_limits(route, lower, upper)
        samples = interpolate_route(route, max_joint_step=.01)
        for q in samples:
            check_configuration(q, 'route_invalid')
        return len(samples)

    @staticmethod
    def _validate_trajectory(trajectory: LulaTrajectory, route: np.ndarray, limits: tuple[np.ndarray, ...],
                             check_configuration: Callable[[np.ndarray, str], None]) -> int:
        """Check the smoothed path independently of its collision-checked waypoints."""
        lower, upper, velocity, acceleration, jerk = limits
        first_q, _ = trajectory.get_joint_targets(float(trajectory.start_time))
        last_q, _ = trajectory.get_joint_targets(float(trajectory.end_time))
        first_q, last_q = np.asarray(first_q), np.asarray(last_q)
        if (first_q.shape != (7,) or last_q.shape != (7,)
                or not np.isfinite(first_q).all() or not np.isfinite(last_q).all()
                or np.max(np.abs(first_q - route[0])) > 1e-6 or np.max(np.abs(last_q - route[-1])) > 1e-6):
            raise PlanningFailure('trajectory_failed', 'Generated trajectory changed the selected joint-space endpoints')
        first, last = float(trajectory.start_time), float(trajectory.end_time)
        if not math.isfinite(first + last) or last <= first or last - first > 120.:
            raise PlanningFailure('trajectory_failed', 'Invalid or excessive generated trajectory duration')
        # Bound both simulation time and the fastest joint's displacement between samples.
        step = min(1/240., .01 / float(np.max(velocity)))
        count = int(math.ceil((last - first) / step)) + 1
        if count > 100000:
            raise PlanningFailure('trajectory_failed', 'Trajectory validation sample bound exceeded')
        previous = None
        for stamp in np.linspace(first, last, count):
            q, qd = trajectory.get_joint_targets(float(stamp))
            q, qd = np.asarray(q, float), np.asarray(qd, float)
            qdd = np.asarray(trajectory.trajectory.eval(float(stamp), 2), float)
            qddd = np.asarray(trajectory.trajectory.eval(float(stamp), 3), float)
            if any(value.shape != (7,) or not np.isfinite(value).all() for value in (q, qd, qdd, qddd)):
                raise PlanningFailure('trajectory_failed', 'Generated trajectory contains invalid joint targets')
            check_joint_limits(q[None, :], lower, upper)
            derivatives = ((qd, velocity), (qdd, acceleration), (qddd, jerk))
            for order, (value, limit) in enumerate(derivatives, start=1):
                if np.any(np.abs(value) > limit * (1 + 1e-6) + 1e-8):
                    raise PlanningFailure('trajectory_failed', 'Generated trajectory exceeds robot derivative limits',
                                          {'derivative': order, 'time': float(stamp)})
            if previous is not None and np.max(np.abs(q - previous)) > .01001:
                raise PlanningFailure('trajectory_failed', 'Generated trajectory validation spacing exceeded')
            previous = q
            check_configuration(q, 'trajectory_failed')
        return count

    def plan(self, target: Pose, start_q: ArrayLike, snapshot: StaticWorldSnapshot,
             position_tolerance: float, orientation_tolerance: float) -> LulaPlanResult:
        """Publish this request's evidence, including work spent on a rejected plan."""
        diagnostics = dict(seed=self.seed, max_iterations=self.max_iterations, global_collision_model=self.collision_model,
            state='initializing', ik_attempts=[], ik_candidates_attempted=0, rrt_waypoints=0,
            world_update_seconds=0., ik_seconds=0., rrt_seconds=0., route_validation_seconds=0.,
            trajectory_generation_seconds=0., trajectory_validation_seconds=0.)
        self._last_diagnostics = diagnostics
        try:
            result = self._plan(target, start_q, snapshot, position_tolerance, orientation_tolerance, diagnostics)
        except Exception as error:
            diagnostics['state'] = 'failed'
            if isinstance(error, PlanningFailure):
                error.details.update(diagnostics)
            raise
        diagnostics['state'] = 'planned'
        self._last_diagnostics = diagnostics.copy()
        return result

    def _plan(self, target: Pose, start_q: ArrayLike, snapshot: StaticWorldSnapshot,
              position_tolerance: float, orientation_tolerance: float, diagnostics: dict) -> LulaPlanResult:
        """Validate the start, then try each full-pose IK solution against the same frozen world."""
        self.clear()
        if target.orientation is None:
            raise PlanningFailure('ik_failed', 'Global planning requires a full end-effector orientation')
        names = self.joint_names
        config = self._config
        model_files = {key: config[key] for key in ('robot_description_path', 'urdf_path')}
        solver = self._sdk.Kinematics(**model_files)
        if tuple(solver.get_joint_names()) != names:
            raise PlanningFailure('joint_mapping_failed', 'IK and RRT joint orders differ')
        position, orientation = self.backend.robot.get_world_pose()
        position, orientation = np.asarray(position, float), np.asarray(orientation, float)
        base_position = position * float(snapshot.meters_per_unit)
        base_rotation = quat_matrix(_validated_quaternion(orientation))
        self._planner.set_robot_base_pose(position, orientation)
        solver.set_robot_base_pose(position, orientation)
        self._planner.set_max_iterations(self.max_iterations)
        # Isaac 5.1 needs the native seed as well for C-space planning.
        self._planner.set_random_seed(self.seed)
        if not self._planner._rrt.set_param('seed', self.seed):
            raise PlanningFailure('planner_unavailable', 'Installed Lula rejected the recorded RRT seed')
        with _time_stage(diagnostics, 'world_update'):
            self._register(snapshot, base_position, base_rotation)
        diagnostics['static_obstacles'] = len(snapshot.obstacles)
        excluded_pairs = adjacent_self_collision_pairs(config['urdf_path'])
        model = self._collision_model
        if model is not None:
            excluded_pairs |= model.certified_self_collision_exclusions
            diagnostics['certified_self_collision_exclusions'] = [
                sorted(pair) for pair in model.certified_self_collision_exclusions]
        check_configuration = partial(self._configuration, snapshot=snapshot, base_position=base_position,
                                      base_rotation=base_rotation, excluded_pairs=excluded_pairs)

        lower, upper = (np.asarray(value, float) for value in solver.get_cspace_position_limits())
        velocity = np.asarray(solver.get_cspace_velocity_limits(), float)
        acceleration = np.asarray(solver.get_cspace_acceleration_limits(), float)
        jerk = np.asarray(solver.get_cspace_jerk_limits(), float)
        limits = (lower, upper, velocity, acceleration, jerk)
        if (any(value.shape != (7,) or not np.isfinite(value).all() for value in limits)
                or np.any(np.minimum.reduce((velocity, acceleration, jerk)) <= 0)):
            raise PlanningFailure('planner_unavailable', 'Installed Franka limits are incomplete')
        start_q = np.asarray(start_q, float)
        if model is not None:
            diagnostics['enhanced_model_metadata_sha256'] = model.metadata_sha256
            diagnostics['collision_model_fingers'] = model.check_gripper(self.backend.robot)
            fixed_position, fixed_rotation = solver.compute_forward_kinematics(model.base_link, start_q)
            diagnostics['base_geometry_preflight'] = model.preflight_base(snapshot,
                np.asarray(fixed_position) * float(snapshot.meters_per_unit), fixed_rotation)
        try:
            check_joint_limits(start_q[None, :], lower, upper)
            check_configuration(start_q, 'invalid_start')
        except PlanningFailure as error:
            raise PlanningFailure('invalid_start', str(error), error.details) from error

        solver.max_num_descents, solver.sampling_seed = 10, self.seed
        solver.ccd_max_iterations, solver.bfgs_max_iterations = 100, 100
        solver.set_default_cspace_seeds([])
        default = np.asarray(self._planner._robot_description.default_c_space_configuration(), float)
        seeds = [start_q, default, np.clip(start_q + np.array([.6, -.3, .4, 0, 0, 0, 0]), lower, upper),
                 np.clip(start_q + np.array([-.6, .3, -.4, 0, 0, 0, 0]), lower, upper)]
        target_rotation = quat_matrix(_validated_quaternion(target.orientation))
        diagnostics['sdk_configuration_sha256'] = {key: hashlib.sha256(Path(config[key]).read_bytes()).hexdigest()
            for key in ('robot_description_path', 'urdf_path', 'rrt_config_path')}
        frame = self.backend.end_effector_frame
        current_position, current_rotation = solver.compute_forward_kinematics(frame, start_q)
        if (np.linalg.norm(np.asarray(current_position) - target.position) <= float(position_tolerance)
                and orientation_error(current_rotation, target_rotation) <= float(orientation_tolerance)):
            diagnostics.update(already_at_goal=True, rrt_waypoints=1, trajectory_validation_samples=0)
            return LulaPlanResult(names, start_q[None, :].copy(), None, 0., velocity, diagnostics)

        solutions = []
        last_failure = PlanningFailure('ik_failed', 'No validated full-pose IK candidate was found')
        for index, seed in enumerate(seeds):
            attempt = dict(index=index)
            diagnostics['ik_attempts'].append(attempt)
            diagnostics['ik_candidates_attempted'] = index + 1
            stage = 'ik'
            try:
                with _time_stage(diagnostics, stage, attempt):
                    goal_q, success = solver.compute_inverse_kinematics(frame,
                        np.asarray(target.position, float), np.asarray(target.orientation, float),
                        warm_start=np.asarray(seed), position_tolerance=min(float(position_tolerance), .001),
                        orientation_tolerance=min(float(orientation_tolerance), .005))
                if not success:
                    attempt['status'] = 'ik_failed'
                    continue
                stage = 'goal_validation'
                goal_q = np.asarray(goal_q, float)
                check_joint_limits(goal_q[None, :], lower, upper)
                fk_position, fk_rotation = solver.compute_forward_kinematics(frame, goal_q)
                position_error = float(np.linalg.norm(np.asarray(fk_position) - target.position))
                angle_error = orientation_error(fk_rotation, target_rotation)
                if position_error > float(position_tolerance) or angle_error > float(orientation_tolerance):
                    raise PlanningFailure('invalid_goal', 'IK forward-kinematics full-pose validation failed',
                        dict(fk_position_error=position_error, fk_orientation_error=angle_error))
                if any(np.max(np.abs(goal_q - existing)) < 1e-6 for existing in solutions):
                    attempt['status'] = 'duplicate_ik'
                    continue
                solutions.append(goal_q.copy())
                check_configuration(goal_q, 'invalid_goal')
                stage = 'rrt'
                with _time_stage(diagnostics, stage, attempt):
                    self._planner.set_cspace_target(goal_q)
                    route = self._planner.compute_path(start_q, np.empty(0, dtype=float))
                if route is None:
                    raise PlanningFailure('search_exhausted', 'Bounded RRT search returned no route')
                stage = 'route_validation'
                with _time_stage(diagnostics, stage):
                    route = route_array(route, expected_dof=len(names))
                    diagnostics['rrt_waypoints'] = len(route)
                    attempt['route_validation_samples'] = self._validate_route(
                        route, start_q, goal_q, lower, upper, check_configuration)

                stage = 'trajectory_generation'
                with _time_stage(diagnostics, stage):
                    self._generator = self._sdk.Generator(**model_files)
                    if tuple(self._generator.get_active_joints()) != names:
                        raise PlanningFailure('joint_mapping_failed', 'Trajectory and RRT joint orders differ')
                    trajectory = self._generator.compute_c_space_trajectory(route)
                if trajectory is None:
                    raise PlanningFailure('trajectory_failed', 'Lula could not generate a joint trajectory')
                stage = 'trajectory_validation'
                with _time_stage(diagnostics, stage):
                    trajectory_samples = self._validate_trajectory(trajectory, route, limits, check_configuration)
                attempt['status'] = 'planned'
                diagnostics.update(selected_ik_index=index, trajectory_validation_samples=trajectory_samples)
                duration = float(trajectory.end_time - trajectory.start_time)
                return LulaPlanResult(names, route.copy(), trajectory, duration, velocity, diagnostics)
            except Exception as error:
                attempt.update(stage=stage, error=str(error))
                if not isinstance(error, PlanningFailure):
                    attempt['status'] = 'error'
                    raise
                attempt['status'] = error.code
                if error.details:
                    attempt['details'] = error.details.copy()
                if stage == 'ik':  # A solver exception aborts the request before it produces a candidate.
                    raise
                last_failure = error
        raise last_failure
