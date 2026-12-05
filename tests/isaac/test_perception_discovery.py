"""V1 depth discovery, dimensions and identity after a measured displacement."""
import numpy as np

from tests.support.isaac_helpers import ROOT, run_scene, until


async def evaluate(stage, metrics):
    from isaacsim.core.prims import SingleXFormPrim
    from robot_skill_stack.integrations.isaac.bootstrap import build_runtime

    bundle = await build_runtime(ROOT / 'config/scenes/playground.toml')
    try:
        model, updater = bundle.world_model, bundle.world_updater
        assert bundle.config.world.provider == 'perception', 'V1 depth perception is required'
        cube = SingleXFormPrim('/World/Objects/Cube', reset_xform_properties=False)
        await until(lambda: updater.health.status == 'fresh' and len(model.visible_objects()) == 1,
                    'V1 did not discover the physical cube')
        obj, = model.visible_objects()
        position, orientation = cube.get_world_pose()
        error = float(np.linalg.norm(obj.pose.position - position))
        size_error = float(np.max(np.abs(obj.size - .05)))
        metrics.update(object_id=obj.object_id, shape=obj.class_name, center_error_mm=1000*error,
                       dimension_error_mm=1000*size_error)
        assert obj.class_name == 'cube' and error < .010 and size_error < .012, metrics
        object_id = obj.object_id
        for _ in range(6):
            stamp = updater.health.last_frame_at
            await until(lambda: updater.health.status == 'fresh' and updater.health.last_frame_at > stamp,
                        'Missing new V1 publication')
            assert [o.object_id for o in model.visible_objects()] == [object_id]
        cube.set_world_pose(position=np.array([.42, .10, .025]), orientation=orientation)
        stamp = updater.health.last_frame_at

        def reacquired():
            if updater.health.status != 'fresh' or updater.health.last_frame_at <= stamp:
                return False
            visible = model.visible_objects()
            return (len(visible) == 1 and visible[0].object_id == object_id and
                    np.linalg.norm(visible[0].pose.position - cube.get_world_pose()[0]) < .015)

        await until(reacquired, 'Moved cube was not reacquired within 15 mm under its original ID')
        metrics['moved_center_error_mm'] = 1000*float(np.linalg.norm(
            model.require(object_id).pose.position - cube.get_world_pose()[0]))
    finally:
        bundle.close()


if __name__ == '__main__':
    raise SystemExit(run_scene('playground.usd', evaluate))
