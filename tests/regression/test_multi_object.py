"""Carry and place two perceived cubes, recovering from an occupied target."""
from contextlib import ExitStack
from unittest.mock import patch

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
        metrics['objects'] = []
        execute = bundle.runtime.execute_async
        for index, (body, object_id, target) in enumerate(zip(
                bodies, ids, ([.48, .22, .025], [.38, .10, .025]))):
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
                with ExitStack() as stack:
                    commands = [stack.enter_context(patch.object(backend, name, wraps=getattr(backend, name)))
                                for name in ('move_to_pose_async', 'open_gripper_async',
                                             'close_gripper_async', 'home_async')]
                    occupied = await execute('place', target=model.require(ids[1]).pose, mode='stable')
                metrics['occupied_target'] = dict(code=getattr(occupied.failure_code, 'value', None),
                                                 backend_commands=sum(c.call_count for c in commands))
                assert occupied.failure_code == FailureCode.TARGET_OCCUPIED and not occupied.ok, occupied.message
                assert not any(c.called for c in commands) and model.held_object_id == object_id
                assert not model.held_object_uncertain and not bundle.runtime.busy

            place = await execute('place', target=Pose(target), mode='stable')
            row['place'] = place.message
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
