"""Fresh GT and camera occupancy, native self-filter inputs, and runtime lifecycle."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from tests.support.isaac_helpers import ROOT, run_scene, until


def verify_robot_returns(payload, view, settings):
    """Compare the published map with the same packet replayed with and without its robot mask."""
    from robot_skill_stack.world.spatial_mapping import OccupancyMap, OccupancyState
    from robot_skill_stack.world.spatial_mapping.rgbd import RgbdMapper
    from robot_skill_stack.world.spatial_mapping.robot_filter import RobotSelfFilter

    robot = RobotSelfFilter(depth_tolerance=settings.robot_depth_tolerance,
                            pose_tolerance=settings.robot_pose_tolerance)
    counts = {}

    def mask(frames, pixels):
        masks = robot.masks(frames, payload.robot_snapshots, pixels_by_camera=pixels)
        counts.update({key: int(np.count_nonzero(values)) for key, values in masks.items()})
        return masks

    def occupied(mask_provider=None):
        grid = OccupancyMap(view.spec, evidence_ttl=settings.evidence_ttl)
        mapper = RgbdMapper(grid, stride=settings.stride, max_rays=settings.max_rays,
                            max_voxel_visits=settings.max_voxel_visits, max_depth=settings.max_depth,
                            max_skew=settings.max_skew, max_frame_age=settings.max_frame_age)
        assert mapper.update(payload.frames, now=view.evaluated_at, mask_provider=mask_provider)
        return grid.snapshot(now=view.evaluated_at).states == OccupancyState.OCCUPIED

    robot_hits = occupied() & ~occupied(mask)
    assert robot_hits.any(), 'Masking produced no measurable change in occupied voxels'
    absent = np.count_nonzero(robot_hits & (view._snapshot.states != OccupancyState.OCCUPIED))
    assert absent > 0, 'Published map retained every robot-only hit'
    return dict(masked_pixels=counts, robot_only_voxels=int(robot_hits.sum()),
                robot_only_voxels_absent=int(absent))


async def check_rgbd(bundle, metrics):
    import omni.kit.app

    runtime, service = bundle.observation_runtime, bundle.spatial_mapping
    updater = bundle.world_updater
    pool = runtime.pool
    cameras = updater.provider.rig.cameras
    assert len(cameras) == 2 and all(pool.cameras[k] is c for k, c in cameras.items())
    packets = deque(maxlen=4)
    submit = service.submit

    def retain(payload):
        accepted = submit(payload)
        if accepted:
            packets.append(payload)
        return accepted

    # Both consumers must receive the very same immutable exposures from the pool.
    batch = pool.batch
    semantic_frames = ()
    shared = False

    def acquire(consumer, *args, **kwargs):
        nonlocal semantic_frames, shared
        frames = batch(consumer, *args, **kwargs)
        if frames and consumer == 'semantic':
            semantic_frames = frames
        if frames and consumer == 'mapping':
            shared |= (len(frames) == len(semantic_frames) == 2 and
                       all(a is b and not a.depth.flags.writeable for a, b in zip(frames, semantic_frames)))
        return frames

    def matching_packet(view):
        exposures = [(r['camera_id'], r['token'], r['acquired_at']) for r in view.source_frames]
        return next((p for p in packets if p.generation == view.generation and
                     [(f.camera_id, f.token, f.acquired_at) for f in p.frames] == exposures), None)

    with patch.object(pool, 'batch', side_effect=acquire), patch.object(service, 'submit', side_effect=retain):
        await until(lambda: shared and updater.health.status == 'fresh' and service.health['fresh'] and
                    matching_packet(service.snapshot()) is not None, 'No shared, fresh RGB-D publication')
        view = service.snapshot()
        payload = matching_packet(view)
    assert set(r['camera_id'] for r in view.source_frames) == set(cameras)
    assert view.timestamp == min(r['acquired_at'] for r in view.source_frames)
    metrics['rgbd'] = dict(age_s=view.evaluated_at-view.timestamp, shared_exposures=shared,
                          **verify_robot_returns(payload, view, service.settings))

    with patch.object(runtime.robot_filter, 'prepare', side_effect=RuntimeError('test pose unavailable')):
        previous = updater.update_count
        await until(lambda: service.health['status'] == 'error' and 'test pose unavailable' in
                    str(service.health['reason']) and updater.health.status == 'fresh' and
                    updater.update_count > previous, 'Filter failure did not isolate the mapping source')
        assert not service.health['fresh']
    await until(lambda: service.health['fresh'] and service.snapshot().timestamp > view.timestamp,
                'No fresh map after robot pose recovery')

    generation = service.generation
    await bundle.world.stop_async()
    await omni.kit.app.get_app().next_update_async()
    assert not service.health['fresh'] and updater.health.status != 'fresh'
    published = service.health['published']
    for _ in range(3):
        await omni.kit.app.get_app().next_update_async()
    assert service.health['published'] == published
    restarted = time.monotonic()
    await bundle.world.play_async()
    await until(lambda: service.health['fresh'] and updater.health.status == 'fresh' and
                service.snapshot().timestamp >= restarted and updater.health.last_frame_at >= restarted,
                'Play did not produce new camera exposures')
    assert service.generation > generation
    metrics['play_generation'] = service.generation


async def evaluate(stage, metrics):
    from robot_skill_stack.integrations.isaac.bootstrap import build_runtime
    from robot_skill_stack.world.spatial_mapping import OccupancyState

    base = (ROOT / 'config/scenes/multiview_perception_final.toml').read_text()
    with TemporaryDirectory() as directory:
        profile = Path(directory) / 'mapping.toml'
        for source in ('ground_truth', 'rgbd'):
            profile.write_text(base.replace('source = "rgbd"', f'source = "{source}"')
                               .replace('[spatial_mapping]', '[spatial_mapping]\n'
                                   'bounds_min = [-0.3,-0.6,-0.02]\nbounds_max = [0.85,0.6,1.12]'))
            bundle = await build_runtime(profile)
            service = bundle.spatial_mapping
            cameras = tuple(bundle.world_updater.provider.rig.cameras.values())
            try:
                assert service.settings.source == source and bundle.config.world.provider == 'multi_view'
                await until(lambda: bundle.world_updater.health.status == 'fresh' and service.health['fresh'],
                            f'Missing fresh {source} or semantic publication')
                view = service.snapshot()
                count = int(np.count_nonzero(view._snapshot.states == OccupancyState.OCCUPIED))
                assert count > 0
                metrics[source + '_occupied_voxels'] = count
                if source == 'ground_truth':
                    from robot_skill_stack.common.types import Pose
                    from robot_skill_stack.world.model import WorldObject
                    from robot_skill_stack.manipulation.placement import PlacementFailureReason

                    assert not view.source_frames
                    probe = WorldObject('placement_probe', size=np.full(3, .05))
                    planner = bundle.runtime.registry.get('place').placement_planner
                    clear = planner.evaluate(probe, Pose([.45, 0., .025]))
                    blocked = planner.evaluate(probe, Pose([.36, -.16, .025]))
                    metrics['gt_placement'] = dict(clear=clear.details, blocked=blocked.details)
                    assert clear.ok and clear.details['free'] == clear.details['queried_voxels']
                    assert blocked.failure_reason == PlacementFailureReason.TARGET_OCCUPIED
                else:
                    await check_rgbd(bundle, metrics)
            finally:
                bundle.close()
            assert service.health['closed'] and not service.health['fresh']
            assert all(camera._closed and camera.camera._render_product is None for camera in cameras)
        metrics['reinitialized_and_closed'] = True


if __name__ == '__main__':
    raise SystemExit(run_scene('multiview_perception_final.usda', evaluate))
