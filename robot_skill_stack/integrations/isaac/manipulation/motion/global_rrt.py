"""Opt-in frozen-world RRT planning followed by timed joint execution on Kit."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import math
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from robot_skill_stack.common.types import GripperState, Pose
from robot_skill_stack.manipulation.backend import BackendResult
from robot_skill_stack.manipulation.motion import MappingSource, MappingSourceProvider
from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure, simulation_progress
from .collision_model import load_enhanced_collision_model, validate_model_selection
from .franka_joints import map_arm_joints
from .frozen_rgbd import capture_frozen_rgbd_world
from .global_solver import execution_solver_scope
from .lula_global import LulaGlobalPlanner
from .static_world import StaticWorldSnapshot, capture_static_world

if TYPE_CHECKING:
    from isaacsim.core.utils.types import ArticulationAction
    from robot_skill_stack.world.spatial_mapping import MappingReadView
    from ..franka_backend import IsaacFrankaBackend
    from .global_solver import PositionIterationLease, _UnchangedSolver


def _action(**kwargs) -> ArticulationAction:
    from isaacsim.core.utils.types import ArticulationAction
    return ArticulationAction(**kwargs)


def _snapshot(backend: IsaacFrankaBackend) -> StaticWorldSnapshot:
    return capture_static_world(robot_prim_path=backend.robot.prim_path)


class GlobalRrtStrategy:
    """Plan against one frozen world and follow the validated trajectory on Kit.

    Live mapping can publish throughout execution. The trace retains the exact
    planning snapshot and, for RGB-D, its original camera publication.
    """
    supports_contact_motion = False
    tracking_limit_rad = .15
    tracking_grace_seconds = .25
    tracking_abort_rad = .40
    settle_seconds = 3.
    physics_stall_seconds = 2.
    terminal_velocity_limit_rad_s = .01
    terminal_settle_seconds = .25

    def __init__(
        self, backend: IsaacFrankaBackend, *, seed: int = 123456, max_iterations: int = 10000,
        collision_model: str = 'stock', obstacle_source: str = 'static',
        mapping_source_provider: MappingSourceProvider | None = None, max_obstacles: int = 64,
        rgbd_representation: str = 'occupied',
        planner_factory: Callable[..., LulaGlobalPlanner] = LulaGlobalPlanner,
        world_capture: Callable[[IsaacFrankaBackend], StaticWorldSnapshot] = _snapshot,
        rgbd_world_capture: Callable[..., tuple[StaticWorldSnapshot, MappingReadView]] = capture_frozen_rgbd_world,
        action_factory: Callable[..., ArticulationAction] = _action, clock: Callable[[], float] = time.perf_counter,
        solver_scope_factory: Callable = execution_solver_scope,
    ) -> None:
        self._backend = backend
        self.seed, self.max_iterations = seed, max_iterations
        self.collision_model = validate_model_selection(collision_model)
        if not isinstance(obstacle_source, str) or obstacle_source not in ('static', 'frozen_rgbd'):
            raise ValueError("global obstacle_source must be 'static' or 'frozen_rgbd'")
        if obstacle_source == 'frozen_rgbd' and self.collision_model != 'enhanced':
            raise ValueError('Frozen RGB-D global motion requires the enhanced collision model')
        if type(max_obstacles) is not int or not 1 <= max_obstacles <= 128:
            raise ValueError('global max_obstacles must be an integer between 1 and 128')
        self.obstacle_source, self.max_obstacles = obstacle_source, max_obstacles
        if rgbd_representation not in ('occupied', 'reconstructed') or (
                rgbd_representation == 'reconstructed' and (obstacle_source != 'frozen_rgbd' or max_obstacles != 64)):
            raise ValueError('Invalid RGB-D representation/source/budget')
        self.rgbd_representation = rgbd_representation
        self._mapping_source_provider, self._rgbd_world_capture = mapping_source_provider, rgbd_world_capture
        self._planner_factory, self._world_capture = planner_factory, world_capture
        self._action, self._clock = action_factory, clock
        self._solver_scope_factory = solver_scope_factory
        self._solver_scope: PositionIterationLease | _UnchangedSolver | None = None
        self._owner, self._closed, self._epoch = threading.get_ident(), False, 0
        self._active_planner: LulaGlobalPlanner | None = None
        self._last_action: ArticulationAction | None = None
        self._state = "ready"
        self._details: dict = {}
        self.last_plan_trace: dict[str, StaticWorldSnapshot | MappingReadView] = {}

    @property
    def diagnostics(self) -> dict[str, object]:
        return dict(self._details, state=self._state, closed=self._closed,
                    motion_strategy="global", seed=self.seed, max_iterations=self.max_iterations,
                    global_collision_model=self.collision_model, global_obstacle_source=self.obstacle_source,
                    global_rgbd_representation=self.rgbd_representation)

    @property
    def mapping_source_provider(self) -> MappingSourceProvider | None:
        return self._mapping_source_provider

    async def _await_rgbd_source(self, epoch: int) -> tuple[MappingSource, tuple[int, int, float]]:
        """Bind the first new accepted publication by generation, revision and acquisition time."""
        started = self._clock()
        audit = {}
        self._details['rgbd_source_admission'] = audit
        try:
            source = self._mapping_source_provider()
            generation = source.generation
            health = source.health
            initial_publications, initial_failures = health['published'], health['failures']
            while True:
                self._live(epoch)
                health = source.health
                if source.generation != generation or health['published'] < initial_publications:
                    raise PlanningFailure('planning_source_generation_changed',
                        'RGB-D mapping changed generation while awaiting a source.')
                if (health.get('closed') or health.get('status') == 'error'
                        or health['failures'] != initial_failures):
                    raise PlanningFailure('planning_source_unavailable',
                        'RGB-D mapping became unavailable during source admission.')
                remaining = 5.-(self._clock()-started)
                if remaining <= 0:
                    raise PlanningFailure('planning_source_timeout',
                        'No new accepted RGB-D publication within five seconds.')
                if health['published'] > initial_publications:
                    if health['published'] != initial_publications+1 or health.get('fresh') is not True:
                        raise PlanningFailure('planning_source_changed',
                            'The first new RGB-D publication is no longer uniquely usable.')
                    view = source.snapshot()
                    identity = (view.generation, view.revision, view.timestamp)
                    if view.generation != generation:
                        raise PlanningFailure('planning_source_generation_changed',
                            'RGB-D mapping changed generation during source selection.')
                    audit['selected_identity'] = identity
                    return source, identity
                try:
                    async with asyncio.timeout(remaining):
                        await self._backend._next_update()
                except asyncio.TimeoutError as error:
                    raise PlanningFailure('planning_source_timeout',
                        'No new accepted RGB-D publication within five seconds.') from error
        except PlanningFailure:
            raise
        except Exception as error:
            raise PlanningFailure('planning_source_unavailable',
                f'RGB-D source admission failed: {type(error).__name__}: {error}') from error
        finally:
            audit['wait_seconds'] = self._clock()-started

    def _capture_world(self, admitted: tuple[MappingSource, tuple[int, int, float]] | None) -> StaticWorldSnapshot:
        self._details['planning_source_captures'] += 1
        if self.obstacle_source == 'static':
            return self._world_capture(self._backend)
        provider, expected = self._mapping_source_provider, None
        if admitted is not None:
            source, expected = admitted
            if provider() is not source:
                raise PlanningFailure('planning_source_changed', 'RGB-D mapping service changed during admission.')
            provider = lambda: source
        snapshot, view = self._rgbd_world_capture(self._backend, provider,
            max_obstacles=self.max_obstacles,
            **({'representation':'reconstructed'} if self.rgbd_representation == 'reconstructed' else {}))
        if expected is not None and (view.generation, view.revision, view.timestamp) != expected:
            raise PlanningFailure('planning_source_changed', 'RGB-D publication changed after source admission.')
        self.last_plan_trace['frozen_rgbd'] = view
        self._details['planning_source'] = snapshot.source_metadata
        return snapshot

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("Global strategy must remain on its owning Kit thread")

    def _failure(self, error: PlanningFailure) -> BackendResult:
        self._state = "failed"
        self._details.update(error.details)
        self._details.update(failure_code=error.code, failure_message=str(error))
        return BackendResult(False, str(error), timed_out=error.code == "execution_timeout")

    def _live(self, epoch: int) -> None:
        if self._closed or epoch != self._epoch:
            raise PlanningFailure("lifecycle_invalidated", "Global strategy was closed or invalidated.")
        if not self._backend.world.is_playing() or not self._backend.is_ready:
            raise PlanningFailure("lifecycle_invalidated", "Simulation stopped or articulation was invalidated.")

    def _hold(self, action: ArticulationAction) -> None:
        self._backend.robot.apply_action(self._action(
            joint_positions=np.asarray(action.joint_positions).copy(),
            joint_velocities=np.zeros_like(action.joint_positions, dtype=float),
            joint_indices=np.asarray(action.joint_indices).copy()))

    async def move_to_pose_async(self, target: Pose, position_tolerance: float | None = None,
                                 orientation_tolerance: float | None = None,
                                 grasp_check: Callable[[], BackendResult | None] | None = None) -> BackendResult:
        """Plan synchronously at the measured start, then execute and settle in physics time."""
        self._assert_owner()
        backend = self._backend
        self._details, self.last_plan_trace = {}, {}
        epoch = self._epoch
        planner = last_action = cancelled = None
        solver_scope = model = None
        stop_at_measured_configuration = False
        result: BackendResult | None = None
        wall_start = None
        elapsed, commanded_updates = 0., 0
        max_tracking_error: float | None = None
        initial_time = initial_index = None
        pos_tol = backend.position_tolerance if position_tolerance is None else position_tolerance
        ori_tol = backend.orientation_tolerance if orientation_tolerance is None else orientation_tolerance
        self._details.update(position_tolerance_m=pos_tol, orientation_tolerance_rad=ori_tol,
            planning_source_captures=0, active_world_obstacle_refreshes=0)
        try:
            self._live(epoch)
            if self._solver_scope is not None:
                try:
                    self._solver_scope.close()
                except Exception as error:
                    raise PlanningFailure("cleanup_failure", f"Previous solver cleanup remains incomplete: {error}") from error
                self._solver_scope = None
            if (target.frame != "world" or target.orientation is None
                    or not np.isfinite(target.position).all()
                    or not np.isfinite(target.orientation).all()
                    or not math.isfinite(pos_tol) or pos_tol <= 0
                    or not math.isfinite(ori_tol) or ori_tol <= 0):
                raise PlanningFailure("invalid_target", "Global planning requires a finite full world-frame pose and positive tolerances.")
            feedback = backend.gripper_feedback()
            if feedback.state != GripperState.FREE:
                raise PlanningFailure("unsupported_payload", "Global carrying is unsupported: payload collision geometry is not modeled.",
                                      {"grasp_state": feedback.state.value})
            if self.collision_model == 'enhanced':
                model = load_enhanced_collision_model()
                self._details['gripper_contract'] = model.check_gripper(backend.robot)
            admitted = None
            if self.rgbd_representation == 'reconstructed':
                self._state = 'waiting_for_rgbd'
                admitted = await self._await_rgbd_source(epoch)
                self._live(epoch)
                if backend.gripper_feedback().state != GripperState.FREE:
                    raise PlanningFailure('unsupported_payload', 'Grasp state changed during RGB-D source admission.')
                self._details['gripper_contract'] = model.check_gripper(backend.robot)
            self._state = "capturing_world"
            snapshot = self._capture_world(admitted)
            self.last_plan_trace["snapshot"] = snapshot
            self._live(epoch)
            model_options = {} if model is None else dict(collision_model=self.collision_model)
            planner = self._planner_factory(backend, seed=self.seed, max_iterations=self.max_iterations,
                **model_options)
            self._active_planner = planner
            names = tuple(planner.joint_names)
            indices = np.asarray(map_arm_joints(names, backend.robot.dof_names), dtype=int)
            start_q = np.asarray(backend.robot.get_joint_positions(), dtype=float)[indices]
            if not np.isfinite(start_q).all():
                raise PlanningFailure("invalid_start", "Current arm configuration is unavailable.")
            initial_time, initial_index = float(backend.world.current_time), int(backend.world.current_time_step_index)
            base_position, base_orientation = backend.robot.get_world_pose()
            self._state = "planning"
            plan = None
            started = self._clock()
            try:
                plan = planner.plan(target, start_q, snapshot,
                    position_tolerance=pos_tol, orientation_tolerance=ori_tol)
            finally:
                self._details["planning_and_validation_wall_seconds"] = self._clock()-started
                self._details.update(planner.diagnostics if plan is None else plan.diagnostics)
            self._live(epoch)
            if model is not None:
                planned_hash = plan.diagnostics.get('sdk_configuration_sha256', {}).get('robot_description_path')
                if planned_hash != model.descriptor_sha256:
                    raise PlanningFailure('collision_model_invalid',
                        'Planned collision description differs from the enforced gripper contract',
                        dict(expected_collision_model_sha256=model.descriptor_sha256,
                            planned_collision_model_sha256=planned_hash))
                self._details['gripper_contract'] = model.check_gripper(backend.robot)
            if tuple(plan.joint_names) != names:
                raise PlanningFailure("joint_mapping_failure", "Planner changed joint order during the request.")
            if (abs(float(backend.world.current_time)-initial_time) > 1e-9
                    or int(backend.world.current_time_step_index) != initial_index
                    or np.max(np.abs(np.asarray(backend.robot.get_joint_positions())[indices]-start_q)) > .005):
                raise PlanningFailure("start_changed", "Robot or simulation state changed while building the static plan.")
            duration = float(plan.duration)
            if duration == 0. and plan.diagnostics.get("already_at_goal", False):
                current = backend.get_end_effector_pose()
                position_error = float(np.linalg.norm(current.position-target.position))
                orientation_error = backend._quat_error(current.orientation, target.orientation)
                self._details.update(position_error_m=position_error,
                    orientation_error_rad=orientation_error, trajectory_duration_seconds=0.)
                if position_error > pos_tol or orientation_error > ori_tol:
                    raise PlanningFailure("final_pose_failure", "No-motion plan failed the actual full-pose check.")
                self._state = "succeeded"
                result = BackendResult(True, "Robot already satisfies the validated full pose.")
                return result
            if not math.isfinite(duration) or duration <= 0 or duration > 120.:
                raise PlanningFailure("trajectory_generation_failure", "Trajectory duration is invalid or exceeds the bounded execution window.")
            self._details["trajectory_duration_seconds"] = duration
            solver_scope = self._solver_scope_factory(backend)
            self._solver_scope = solver_scope
            self._details["execution_solver"] = dict(solver_scope.diagnostics)
            self._state = "executing"
            wall_start = self._clock()
            last_progress_wall, previous_time, previous_index = wall_start, initial_time, initial_index
            bad_tracking_since = None
            terminal_settled_since = None
            terminal_commanded = False
            for step in range(backend.max_motion_steps):
                self._live(epoch)
                if model is not None:
                    self._details['gripper_contract'] = model.check_gripper(backend.robot)
                sim_time, sim_index = float(backend.world.current_time), int(backend.world.current_time_step_index)
                advanced = simulation_progress(previous_time, sim_time, previous_index, sim_index,
                    maximum_pause_seconds=self.physics_stall_seconds,
                    stalled_wall_seconds=self._clock()-last_progress_wall)
                if sim_time < initial_time-1e-9 or sim_index < initial_index:
                    raise PlanningFailure("lifecycle_invalidated", "Simulation reset invalidated the trajectory.")
                if advanced:
                    last_progress_wall = self._clock()
                previous_time, previous_index = sim_time, sim_index
                elapsed = sim_time-initial_time
                if self._clock()-wall_start > max(15., 5.*duration+10.):
                    raise PlanningFailure("execution_timeout", "Trajectory execution exceeded its wall-clock watchdog.")
                if elapsed > duration+self.settle_seconds:
                    raise PlanningFailure("final_pose_failure", "Trajectory ended without satisfying final joint, pose and velocity checks.")
                if step and not advanced:
                    await backend._next_update()
                    continue
                position, orientation = backend.robot.get_world_pose()
                if (np.linalg.norm(np.asarray(position)-base_position) > 1e-5
                        or backend._quat_error(orientation, base_orientation) > 1e-5):
                    raise PlanningFailure("lifecycle_invalidated", "Robot base moved after the planning snapshot.")
                q, qd = plan.trajectory.get_joint_targets(min(elapsed, duration))
                q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
                if elapsed >= duration:
                    qd = np.zeros(7)
                if q.shape != (7,) or qd.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(qd).all():
                    raise PlanningFailure("execution_failure", "Trajectory returned an invalid joint command.")
                actual = np.asarray(backend.robot.get_joint_positions(), dtype=float)[indices]
                actual_velocity = np.asarray(backend.robot.get_joint_velocities(), dtype=float)[indices]
                if actual_velocity.shape != (7,) or not np.isfinite(actual_velocity).all():
                    raise PlanningFailure("execution_failure", "Measured arm joint velocity is unavailable.")
                arm_speed = float(np.max(np.abs(actual_velocity)))
                self._details["measured_arm_velocity_rad_s"] = arm_speed
                tracking_error = float(np.max(np.abs(actual-q)))
                if math.isfinite(tracking_error):
                    max_tracking_error = max(max_tracking_error or 0., tracking_error)
                if not np.isfinite(actual).all() or tracking_error > self.tracking_abort_rad:
                    raise PlanningFailure("tracking_failure", "Joint tracking exceeded the immediate abort bound.",
                                          {"tracking_error_rad": tracking_error})
                if tracking_error > self.tracking_limit_rad:
                    bad_tracking_since = sim_time if bad_tracking_since is None else bad_tracking_since
                    if sim_time-bad_tracking_since >= self.tracking_grace_seconds:
                        raise PlanningFailure("tracking_failure", "Joint tracking remained outside the declared bound.",
                                              {"tracking_error_rad": tracking_error})
                else:
                    bad_tracking_since = None
                current = backend.get_end_effector_pose()
                pos_error = float(np.linalg.norm(current.position-target.position))
                ori_error = float(backend._quat_error(current.orientation, target.orientation))
                self._details.update(position_error_m=pos_error, orientation_error_rad=ori_error)
                terminal_valid = (terminal_commanded and elapsed >= duration and pos_error <= pos_tol
                        and ori_error <= ori_tol and tracking_error <= .05
                        and arm_speed <= self.terminal_velocity_limit_rad_s)
                if terminal_valid:
                    terminal_settled_since = sim_time if terminal_settled_since is None else terminal_settled_since
                    if sim_time-terminal_settled_since >= self.terminal_settle_seconds:
                        break
                else:
                    terminal_settled_since = None
                last_action = self._action(joint_positions=q, joint_velocities=qd, joint_indices=indices)
                backend.robot.apply_action(last_action)
                commanded_updates += 1
                terminal_commanded = terminal_commanded or elapsed >= duration
                self._last_action = last_action
                await backend._next_update()
                if grasp_check is not None and grasp_check() is not None:
                    raise PlanningFailure("unsupported_payload", "Grasp state changed during unsupported carrying motion.")
            else:
                raise PlanningFailure("execution_timeout", "Trajectory exceeded the backend's control-update budget.")
            self._state = "succeeded"
            result = BackendResult(True, "Global joint trajectory reached the requested pose.")
        except PlanningFailure as error:
            stop_at_measured_configuration = error.code == 'unsupported_gripper_configuration'
            result = self._failure(error)
        except asyncio.CancelledError as error:
            cancelled = error
            self._state = "cancelled"
            self._details["failure_message"] = str(error)
            raise
        except Exception as error:
            code = ("unsupported_geometry" if self._state == "capturing_world" else
                    "execution_failure" if self._state == "executing" else "planning_failure")
            result = self._failure(PlanningFailure(code,
                f"Global {code}: {type(error).__name__}: {error}"))
        finally:
            errors = []
            self._details["final_hold"] = False
            try:
                # Lifecycle invalidation can make even a zero-velocity hold stale.
                can_hold = (last_action is not None and epoch == self._epoch and not self._closed
                    and backend.is_ready and backend.world.is_playing()
                    and float(backend.world.current_time) >= initial_time
                    and int(backend.world.current_time_step_index) >= initial_index)
            except Exception:
                can_hold = False
            if can_hold:
                try:
                    # A gripper rejection requires a hold at the measured arm configuration.
                    if stop_at_measured_configuration:
                        indices = np.asarray(last_action.joint_indices)
                        measured = np.asarray(backend.robot.get_joint_positions(), dtype=float)[indices]
                        if measured.shape != (7,) or not np.isfinite(measured).all():
                            raise RuntimeError('Cannot hold invalid measured arm state after gripper rejection')
                        last_action = self._action(joint_positions=measured, joint_indices=indices)
                        self._details['final_hold_mode'] = 'measured arm configuration after gripper rejection'
                    self._hold(last_action)
                    self._details["final_hold"] = True
                except Exception as error:
                    errors.append(error)
            if solver_scope is not None:
                try:
                    solver_scope.close()
                    self._details["execution_solver"] = dict(solver_scope.diagnostics)
                    if self._solver_scope is solver_scope:
                        self._solver_scope = None
                except Exception as error:
                    errors.append(error)
            self._last_action = None
            if planner is not None:
                try:
                    planner.close()
                except Exception as error:
                    errors.append(error)
            self._active_planner = None
            self._details["commanded_updates"] = commanded_updates
            if wall_start is not None:
                self._details.update(execution_wall_seconds=self._clock()-wall_start,
                    execution_sim_seconds=elapsed, max_tracking_error_rad=max_tracking_error)
            if errors:
                self._details["cleanup_errors"] = [str(error) for error in errors]
                if cancelled is not None:
                    for error in errors:
                        cancelled.add_note(f"Global cleanup also failed: {error}")
                elif result is not None:
                    if not result.ok:
                        self._details["primary_failure"] = dict(code=self._details["failure_code"], message=result.message)
                    result.ok, result.message = False, f"Global cleanup failed: {errors[0]}"
                    self._details.update(failure_code="cleanup_failure", failure_message=result.message)
                    self._state = "failed"
                else:
                    raise errors[0]
            if result is not None:
                result.details = self.diagnostics
        return result

    def close(self) -> None:
        self._assert_owner()
        if self._closed:
            if self._solver_scope is not None:
                self._solver_scope.close()
                self._solver_scope = None
            return
        # Invalidate first: even a failed final hold must not leave a live plan.
        self._closed, self._epoch, self._state = True, self._epoch+1, "closed"
        errors = []
        try:
            if (self._last_action is not None and self._backend.is_ready
                    and self._backend.world.is_playing()):
                indices = np.asarray(self._last_action.joint_indices)
                actual = np.asarray(self._backend.robot.get_joint_positions())[indices]
                self._backend.robot.apply_action(self._action(joint_positions=actual,
                    joint_velocities=np.zeros(7), joint_indices=indices))
        except Exception as error:
            errors.append(error)
        if self._active_planner is not None:
            try:
                self._active_planner.close()
            except Exception as error:
                errors.append(error)
        if self._solver_scope is not None:
            try:
                self._solver_scope.close()
                self._solver_scope = None
            except Exception as error:
                errors.append(error)
        if errors:
            for error in errors[1:]:
                errors[0].add_note(f"Global shutdown also failed: {error}")
            raise errors[0]
