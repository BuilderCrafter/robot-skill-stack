"""Functional workloads using the existing manipulation skills and physical veto."""
from collections import Counter, deque
import hashlib
import json
import time
from unittest.mock import patch

import numpy as np
import omni.kit.app
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from isaacsim.core.simulation_manager import SimulationManager

from robot_skill_stack.common.rotations import quat_matrix
from robot_skill_stack.common.types import Pose
from robot_skill_stack.integrations.isaac.manipulation.motion.direct import DirectRmpflowStrategy
from robot_skill_stack.integrations.isaac.manipulation.motion.static_world import capture_static_world
from robot_skill_stack.manipulation.motion.joint_route import PlanningFailure
from tests.isaac import test_global_planning as acceptance
from tests.isaac.solver_accuracy import actor_counts, solver_counts
from tests.support import global_native as fixture
from tests.support.global_physical import PhysicalMotionEvaluator, physical_obstacles_from_static, robot_parts_from_capture
from tests.support.isaac_helpers import playground_cube


def enable_contact_reports(stage):
    root = stage.GetPrimAtPath('/Franka')
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
    for path in ('/World/Objects/Cube', '/World/GroundPlane/CollisionPlane'):
        prim = stage.GetPrimAtPath(path)
        if prim:
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)


def partial_objects():
    return json.loads((fixture.ROOT/'tests/fixtures/global_partial.json').read_text())


def prepare_global(app, directory, workload):
    stage = fixture.prepare_stage(app)
    for index, item in enumerate(partial_objects() if workload != 'open_home' else ()):
        cube = UsdGeom.Cube.Define(stage, item['path'])
        cube.GetSizeAttr().Set(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(3.+index,3.,3.))
        cube.AddScaleOp().Set(Gf.Vec3f(*item['dimensions']))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(.75,.18,.08)])
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr().Set(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr().Set(True)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
    profile = directory/'global.toml'
    source = 'frozen_rgbd' if workload == 'rgbd' else 'static'
    profile.write_text(acceptance.profile_text(source, (fixture.ROOT/'tests/fixtures/global_rgbd_partial.toml').read_text()))
    return stage, profile


async def skill(bundle, name, **options):
    world, backend = bundle.world, bundle.backend
    step, sim, wall = world.current_time_step_index, world.current_time, time.monotonic()
    start = backend.robot.get_joint_positions()[:7].copy()
    result = await bundle.runtime.execute_async(name, **options)
    seconds = time.monotonic()-wall
    retain = ('planning_and_validation_wall_seconds','execution_wall_seconds','execution_sim_seconds',
              'max_tracking_error_rad','position_error_m','orientation_error_rad','measured_arm_velocity_rad_s',
              'trajectory_duration_seconds','commanded_updates','final_hold','execution_solver','already_at_goal',
              'planning_source','rgbd_source_admission','failure_code','failure_message','steps')
    return dict(ok=result.ok, message=result.message, wall_s=seconds, sim_s=world.current_time-sim,
                physics_hz=(world.current_time_step_index-step)/seconds, start_q=start,
                joint_displacement_rad=float(np.max(abs(backend.robot.get_joint_positions()[:7]-start))),
                **{k:result.details[k] for k in retain if k in result.details})


async def hold(bundle, seconds, *, object_prim=None, target=None):
    world, backend = bundle.world, bundle.backend
    start = world.current_time
    pose0 = backend.get_end_effector_pose()
    q0 = backend.robot.get_joint_positions()[:7]
    previous_q, travel = q0.copy(), np.zeros(7)
    target_errors = []
    samples = []
    if object_prim:
        p0, r0 = object_prim.get_world_pose()
        offset0 = quat_matrix(pose0.orientation).T @ (p0-pose0.position)
    while world.current_time-start < seconds-1e-8:
        await omni.kit.app.get_app().next_update_async()
        pose = backend.get_end_effector_pose()
        q = backend.robot.get_joint_positions()[:7]
        travel += np.abs(q-previous_q)
        previous_q = q.copy()
        if target is not None:
            target_errors.append([np.linalg.norm(pose.position-target.position),
                                  backend._quat_error(pose.orientation,target.orientation)])
        row = [np.linalg.norm(pose.position-pose0.position), backend._quat_error(pose.orientation,pose0.orientation),
               np.max(abs(q-q0)), np.max(abs(backend.robot.get_joint_velocities()[:7]))]
        if object_prim:
            p, r = object_prim.get_world_pose()
            offset = quat_matrix(pose.orientation).T @ (p-pose.position)
            row.extend([np.linalg.norm(p-p0), backend._quat_error(r,r0), np.linalg.norm(offset-offset0)])
        samples.append(row)
    names = ('tcp_drift_m','orientation_drift_rad','joint_drift_rad','arm_speed_rad_s',
             'object_drift_m','object_rotation_rad','object_relative_slip_m')
    return dict(zip(names,np.max(samples,axis=0)), sim_s=world.current_time-start, samples=len(samples),
                end_speed_rad_s=samples[-1][3], final_tcp=pose.position,
                excess_joint_travel_rad=np.max(travel-abs(previous_q-q0)),
                max_target_errors=np.max(target_errors,axis=0) if target_errors else None)


def contacts(samples):
    pairs = Counter()
    for sample in samples:
        for contact in sample['contacts']:
            pairs[contact['sensor']+' -> '+contact['obstacle']] += 1
    steps = sorted({s['step'] for s in samples})
    return dict(steps=len(steps), steps_with_contact=sum(bool(s['contacts']) for s in samples),
                saturated=any(s['saturated'] for s in samples), pairs=dict(pairs),
                continuous=bool(steps) and steps==list(range(steps[0],steps[-1]+1)))


async def contact_run(bundle, integrated, row):
    from tests.support.multiview_native import set_viewpoint
    from tests.support.spatial_mapping_runtime import EYES
    backend, model = bundle.backend, bundle.world_model
    if integrated:
        for cam,eye in zip(bundle.world_updater.provider.rig.cameras.values(), EYES):
            set_viewpoint(cam, eye, target=(.15,0.,.45))
    for _ in range(60):
        await omni.kit.app.get_app().next_update_async()
    observer = acceptance.Observer(bundle)
    observer.arm_commands_allowed = True
    try:
        if not integrated:
            for name, pos in [('direct_start',fixture.START),('direct_cross',fixture.GOAL)]:
                row[name] = await skill(bundle,'move_to_pose',target=Pose(pos,fixture.ORIENTATION))
            row['direct_home'] = await skill(bundle,'home')
            row['direct_hold'] = await hold(bundle,1.,target=backend.named_poses['home'])
            row['direct_contacts'] = contacts(observer.samples)
        cube = playground_cube()
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            objects = [o for o in model.visible_objects() if o.class_name=='cube' and o.graspable]
            if len(objects)==1:
                break
            await omni.kit.app.get_app().next_update_async()
        else:
            row['contact_refusal'] = 'No unique graspable cube within 20 s'
            return
        oid = objects[0].object_id
        initial, initial_rotation = cube.get_world_pose()
        row['cube_start'] = initial
        begin = len(observer.samples)
        row['pick'] = await skill(bundle,'pick',object_id=oid)
        lifted = cube.get_world_pose()[0]
        row['lift_m'] = lifted[2]-initial[2]
        row['grip_after_pick'] = backend.gripper_feedback().state.value
        row['identity_held'] = model.held_object_id==oid and not model.held_object_uncertain
        if row['pick']['ok'] and row['identity_held'] and row['lift_m'] > .06:
            row['grasp_hold'] = await hold(bundle,1.,object_prim=cube)
            tcp = backend.get_end_effector_pose()
            offset = quat_matrix(tcp.orientation).T @ (cube.get_world_pose()[0]-tcp.position)
            row['transfer'] = await skill(bundle,'home')
            tcp = backend.get_end_effector_pose()
            row['transfer_slip_m'] = np.linalg.norm(quat_matrix(tcp.orientation).T @ (cube.get_world_pose()[0]-tcp.position)-offset)
            row['grip_after_transfer'] = backend.gripper_feedback().state.value
            if row['transfer']['ok']:
                target = Pose([.4465,.25,initial[2]])
                row['place'] = await skill(bundle,'place',target=target,mode='stable')
                row['released'] = model.held_object_id is None
                row['grip_after_place'] = backend.gripper_feedback().state.value
                row['placed_hold'] = await hold(bundle,2.,object_prim=cube)
                final, rotation = cube.get_world_pose()
                row['placement_error_m'] = np.linalg.norm(final-target.position)
                row['rotation_from_initial_rad'] = backend._quat_error(rotation, initial_rotation)
        row['contact_observer'] = contacts(observer.samples[begin:])
    finally:
        observer.restore()


class StationaryRequest:
    """Keep the native arm interlock closed throughout a zero-motion probe."""
    def __init__(self, primary):
        self.primary = primary

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def plan(self, *args, **kwargs):
        plan = self.primary.plan(*args, **kwargs)
        if plan.duration != 0 or plan.trajectory is not None or not plan.diagnostics.get('already_at_goal'):
            raise PlanningFailure('unexpected_moving_plan', 'Probe requires a validated stationary plan')
        return plan


async def global_run(bundle, stage, workload, row):
    backend = bundle.backend
    strategy = backend.motion_strategy
    rgbd = workload == 'rgbd'
    with patch.object(backend,'_motion_strategy',DirectRmpflowStrategy(backend)):
        row['setup'] = await skill(bundle,'move_to_pose',target=Pose(fixture.START,fixture.ORIENTATION))
    if not row['setup']['ok']:
        return
    view = None
    if workload != 'open_home':
        objects = {o['path']:o for o in partial_objects()}
        view = SimulationManager.get_physics_sim_view().create_rigid_body_view(list(objects))
        poses = np.array([[*objects[p]['center'],0,0,0,1] for p in view.prim_paths],np.float32)
        for path, item in objects.items():
            stage.GetPrimAtPath(path).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*item['center']))
        view.set_transforms(poses,np.arange(len(poses),dtype=np.int32))
        initial_props = np.asarray(view.get_transforms()).copy()
    inputs = deque(maxlen=4)
    if rgbd:
        service = bundle.spatial_mapping
        submit = service.submit
        def retained(payload):
            ok = submit(payload)
            if ok:
                inputs.append(payload)
            return ok
        service.submit = retained
        start, first = time.monotonic(), service.health['published']
        while time.monotonic()-start < 30:
            await omni.kit.app.get_app().next_update_async()
            if time.monotonic()-start >= 8 and service.health['published']-first >= 8 and service.health['fresh']:
                break
        row['warm_mapping'] = dict(service.health)
    observer = acceptance.Observer(bundle)
    factory = strategy._planner_factory
    try:
        paths = tuple(str(p.GetPath()) for p in stage.Traverse())
        meshes,_ = fixture._capture_robot_meshes(stage,stage.GetPrimAtPath('/Franka'))
        assert paths == tuple(str(p.GetPath()) for p in stage.Traverse())
        parts = robot_parts_from_capture(meshes)
        assert len({p.body for p in parts}) == 11
        physical = physical_obstacles_from_static(capture_static_world(stage,'/Franka'))
        for label in ('global_move','global_home','already_at_goal'):
            state = {}
            def pin(frozen):
                if frozen is not None:
                    state['publication'] = dict(generation=frozen.generation,revision=frozen.revision,
                        timestamp=frozen.timestamp, frames=frozen.source_frames, age_s=frozen.evaluated_at-frozen.timestamp,
                        original_time=frozen.timestamp==min(f['acquired_at'] for f in frozen.source_frames),
                        inferred_models=len(frozen.inferred.models), inference_reason=frozen.inferred.reason,
                        pinned=any(p.generation==frozen.generation and min(f.acquired_at for f in p.frames)==frozen.timestamp for p in inputs))
            def planner(*args,**kwargs):
                primary = factory(*args,**kwargs)
                original_plan = primary.plan
                def timed_plan(*args,**kwargs):
                    start = time.monotonic()
                    try:
                        return original_plan(*args,**kwargs)
                    finally:
                        state['lula_plan_wall_s'] = time.monotonic()-start
                primary.plan = timed_plan
                if label=='already_at_goal':
                    return StationaryRequest(primary)
                return acceptance.VetoPlanner(primary,backend,observer,parts,physical,state,
                                              view is not None and label=='global_move',pin if rgbd else None)
            observer.arm_commands_allowed = False
            commands_before = len(observer.actions)
            sample_before = len(observer.samples)
            reads = []
            apply = backend.robot.apply_action
            def observed(action,*args,**kwargs):
                result = apply(action,*args,**kwargs)
                if len(reads)<2:
                    reads.append([solver_counts(stage),actor_counts()])
                return result
            with patch.object(strategy,'_planner_factory',planner), patch.object(backend.robot,'apply_action',observed):
                if label=='global_home':
                    result = await skill(bundle,'home')
                else:
                    goal = Pose(fixture.GOAL,fixture.ORIENTATION) if label=='global_move' else backend.get_end_effector_pose()
                    result = await skill(bundle,'move_to_pose',target=goal)
            row[label] = result
            result.update(command_counts=reads, after_counts=[solver_counts(stage),actor_counts()],
                          observed_actions=len(observer.actions)-commands_before,
                          contacts=contacts(observer.samples[sample_before:]), blocked_attempts=observer.blocked_arm_attempts)
            if 'plan' in state:
                plan = state['plan']
                result.update(route=plan['route'], trajectory_samples=len(plan['trajectory_q']),
                    trajectory_sha256=hashlib.sha256(np.asarray(plan['trajectory_q'],dtype='<f8').tobytes()).hexdigest())
            for key in ('physical_evaluation','straight_control_evaluation'):
                if key in state:
                    result[key] = {k:v for k,v in state[key].items() if k in
                                   ('status','execution_allowed','experimental_owner_wait_seconds','worker_seconds')}
            for key in ('publication','detour_deviation_rad','planner_closed','lula_plan_wall_s'):
                if key in state:
                    result[key] = state[key]
            if label != 'already_at_goal':
                contact = result['contacts']
                result['physically_accepted'] = bool(result['ok'] and result.get('planner_closed')
                    and result.get('physical_evaluation',{}).get('execution_allowed') and result['observed_actions'] > 0
                    and result['joint_displacement_rad'] > .05 and contact['continuous']
                    and not contact['steps_with_contact'] and not contact['saturated'] and not result['blocked_attempts'])
            if label!='already_at_goal' and result['ok']:
                observer.arm_commands_allowed = False
                goal = Pose(fixture.GOAL,fixture.ORIENTATION) if label=='global_move' else backend.named_poses['home']
                row[label+'_hold'] = await hold(bundle,5.,target=goal)
                row[label+'_hold'].update(counts=[solver_counts(stage),actor_counts()],
                    contacts=contacts(observer.samples[sample_before:]), blocked_attempts=observer.blocked_arm_attempts)
            if label=='global_move' and not result['ok']:
                break
        if view is not None:
            row['fixtures_unchanged'] = np.array_equal(initial_props,view.get_transforms())
    finally:
        if rgbd:
            service.submit = submit
        observer.restore()


async def motions(bundle, stage, workload, row):
    acceptance.fixture = fixture
    acceptance.PhysicalMotionEvaluator = PhysicalMotionEvaluator
    if workload in ('global','rgbd','open_home'):
        await global_run(bundle,stage,workload,row)
    else:
        await contact_run(bundle,workload=='integrated',row)
