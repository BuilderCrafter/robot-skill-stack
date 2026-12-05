"""Carry and place two perceived cubes, recovering from an occupied target."""
import time
from contextlib import ExitStack
from unittest.mock import AsyncMock, patch

import numpy as np

from tests.support.isaac_helpers import ROOT, run_scene, until


async def evaluate(stage, metrics):
    from isaacsim.core.prims import SingleXFormPrim
    from pxr import Gf, UsdGeom, UsdPhysics
    from robot_skill_stack.common.types import GripperState, Pose
    from robot_skill_stack.integrations.isaac.bootstrap import build_runtime
    from robot_skill_stack.runtime.skill import FailureCode

    second_path = '/World/Objects/PhaseASecondCube'
    cube = UsdGeom.Cube.Define(stage, second_path)
    cube.CreateSizeAttr(.05)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(.40, -.14, .025))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(.05)

    # Inside the mapping grid and outside the V1 semantic workspace (x > 0.70 m).
    blocker = UsdGeom.Cube.Define(stage, '/World/PlacementBlock')
    blocker.CreateSizeAttr(1.)
    blocker.AddTranslateOp().Set(Gf.Vec3d(.755, -.10, .0225))
    blocker.AddScaleOp().Set(Gf.Vec3f(.09, .12, .045))
    UsdPhysics.CollisionAPI.Apply(blocker.GetPrim())

    bundle = await build_runtime(ROOT / 'config/scenes/playground.toml')
    try:
        model, updater, backend = bundle.world_model, bundle.world_updater, bundle.backend
        bodies = [SingleXFormPrim(path, reset_xform_properties=False)
                  for path in ('/World/Objects/Cube', second_path)]
        await until(lambda: updater.health.status == 'fresh' and len(model.visible_objects()) == 2,
                    'Two distinct cubes were not discovered')
        # Match once before motion. Keep the same physical body and track ID for all later checks.
        ids = [min(model.visible_objects(), key=lambda o: np.linalg.norm(
            o.pose.position - body.get_world_pose()[0])).object_id for body in bodies]
        assert len(set(ids)) == 2
        assert bundle.spatial_mapping.settings.source == 'rgbd' and bundle.spatial_mapping.settings.automatic_robot_filter
        await until(lambda: bundle.spatial_mapping.health['fresh'], 'No fresh robot-filtered RGB-D map')
        metrics['mapping_source'] = 'rgbd'
        metrics['objects'] = []
        execute = bundle.runtime.execute_async
        for index, (body, object_id, xy) in enumerate(zip(bodies, ids, ((.48, .22), (.38, .10)))):
            initial = body.get_world_pose()[0].copy()
            row = dict(id=object_id)
            metrics['objects'].append(row)
            pick = await execute('pick', object_id=object_id)
            row['pick'] = pick.message
            lifted = body.get_world_pose()[0].copy()
            row['lift_mm'] = 1000*float(lifted[2] - initial[2])
            assert pick.ok and row['lift_mm'] > 60 and model.held_object_id == object_id, row
            assert not model.held_object_uncertain and backend.gripper_feedback().state == GripperState.HELD
            home = await execute('home')
            carried = body.get_world_pose()[0]
            row['carried_distance_mm'] = 1000*float(np.linalg.norm(carried - lifted))
            assert home.ok and model.held_object_id == object_id, home.message
            assert carried[2] > initial[2] + .06 and row['carried_distance_mm'] > 10, row

            if index == 0:
                await until(lambda: updater.health.status == 'fresh' and model.require(ids[1]).visible,
                            'Second cube unavailable for occupied placement')
                # This part of the top face lies on the nominal sparse ray lattice.
                blocked_center = [.755, -.07, model.require(object_id).size[2] / 2]
                visible = model.visible_objects()
                assert set(o.object_id for o in visible) <= set(ids)
                assert all(np.linalg.norm(o.pose.position[:2] - blocked_center[:2]) > .10 for o in visible)
                with ExitStack() as stack:
                    commands = [stack.enter_context(patch.object(backend, name, new_callable=AsyncMock,
                                                             side_effect=AssertionError('Blocked target commanded motion')))
                                for name in ('move_to_pose_async', 'open_gripper_async',
                                             'close_gripper_async', 'home_async')]
                    occupied = await execute('place', target=Pose(blocked_center), mode='stable')
                metrics['occupied_target'] = dict(code=getattr(occupied.failure_code, 'value', None),
                                                 backend_commands=sum(c.call_count for c in commands), held_id=model.held_object_id,
                                                 target_m=blocked_center, visible_ids=[o.object_id for o in visible],
                                                 occupancy=occupied.details.get('placement_planner_details'))
                assert occupied.failure_code == FailureCode.TARGET_OCCUPIED and not occupied.ok, occupied.message
                assert not any(c.called for c in commands) and model.held_object_id == object_id
                assert occupied.details['placement_planner_details']['occupied'] > 0
                assert not model.held_object_uncertain and not bundle.runtime.busy

            # Request floor contact for the measured held-object height.
            target = [*xy, model.require(object_id).size[2] / 2]
            row['target_m'] = target
            place = await execute('place', target=Pose(target), mode='stable')
            row.update(place=place.message, occupancy=place.details.get('placement_planner_details'),
                       release_confirmed=place.details.get('release_confirmed'),
                       retreat_ok=place.details.get('retreat_ok'), verified=place.details.get('placement_verified'),
                       visible_at_retreat=model.require(object_id).visible,
                       semantic_age_s=time.monotonic() - updater.health.last_frame_at,
                       physical_error_at_retreat_mm=1000*float(np.linalg.norm(body.get_world_pose()[0] - target)))
            assert place.ok and model.held_object_id is None, place.message
            assert backend.gripper_feedback().state == GripperState.FREE
            home = await execute('home')
            assert home.ok and not bundle.runtime.busy, home.message
            await until(lambda: updater.health.status == 'fresh' and
                        {o.object_id for o in model.visible_objects()} == set(ids),
                        'Both original tracks must be visible after placement')
            for track_id, physical in zip(ids, bodies):
                assert np.linalg.norm(model.require(track_id).pose.position - physical.get_world_pose()[0]) < .025
            row['placement_error_mm'] = 1000*float(np.linalg.norm(body.get_world_pose()[0] - target))
            assert row['placement_error_mm'] < 25, row
    finally:
        bundle.close()


if __name__ == '__main__':
    raise SystemExit(run_scene('playground.usd', evaluate))
