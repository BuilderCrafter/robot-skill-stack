"""Live multiview geometry and freshness in the fixed scene and during a pre-grasp approach."""
import asyncio
import time
from unittest.mock import patch

import numpy as np

from tests.support.isaac_helpers import ROOT, run_scene, until


TRUTH = dict(Square=('cube', (.36, -.16, .0275), (.055, .055, .055)),
             Rectangle=('cube', (.54, .16, .024), (.068, .042, .048)),
             SmallSphere=('sphere', (.36, .16, .022), (.044,)*3),
             LargeSphere=('sphere', (.54, -.16, .03), (.060,)*3))


def snapshot(model):
    rows = []
    for obj in model.visible_objects():
        g = obj.geometry
        dims = g.box_size if obj.class_name == 'cube' else np.full(3, 2*g.radius) if obj.class_name == 'sphere' else obj.size
        rows.append(dict(id=obj.object_id, shape=obj.class_name, center=obj.pose.position.tolist(),
            dimensions=dims.tolist(), confidence=obj.confidence, graspable=obj.graspable,
            views=obj.metadata.get('contributing_views'), last_seen=obj.last_seen,
            reason=g.metadata.get('reason'), parameter_reason=g.metadata.get('parameter_reason')))
    return rows


def score(rows):
    # Evaluation only: no scene identities, dimensions or positions enter detection.
    assigned, used = {}, set()
    for distance, name, index in sorted((np.linalg.norm(np.asarray(row['center'])-center), name, i)
            for name, (_, center, _) in TRUTH.items() for i, row in enumerate(rows)):
        if distance <= .06 and name not in assigned and index not in used:
            assigned[name] = index
            used.add(index)
    result = []
    for name, (shape, center, dimensions) in TRUTH.items():
        if name not in assigned:
            result.append(dict(name=name, detected=False, passed=False))
            continue
        row = rows[assigned[name]]
        measured = row['dimensions']
        if shape == row['shape'] == 'cube':
            measured, dimensions = sorted(measured[:2])+measured[2:], sorted(dimensions[:2])+list(dimensions[2:])
        position_error = float(np.linalg.norm(np.asarray(row['center'])-center)*1000)
        dimension_error = float(np.max(abs(np.asarray(measured)-dimensions))*1000)
        result.append(dict(row, name=name, detected=True, position_error_mm=position_error,
            dimension_error_mm=dimension_error,
            passed=row['shape']==shape and position_error<=10 and dimension_error<=10 and row['graspable']))
    return dict(objects=result, extras=len(rows)-len(used), passed=len(rows)==4 and all(r['passed'] for r in result))


async def evaluate(stage, metrics):
    import omni.kit.app
    from robot_skill_stack.integrations.isaac.bootstrap import build_runtime

    kit = omni.kit.app.get_app()
    bundle = await build_runtime(ROOT / 'config/scenes/multiview_perception_final.toml')
    updater, model = bundle.world_updater, bundle.world_model
    try:
        await until(lambda: updater.update_count >= 6 and len(model.visible_objects()) == 4,
                    'No stable four-object acquisition', timeout=15.)
        stamps = updater.health
        expected = score(snapshot(model))
        metrics['objects'] = expected['objects']
        assert expected['passed'], expected
        ids = [row['id'] for row in expected['objects']]
        cameras = set(bundle.config.multi_view.camera_prim_paths)
        views = {view for row in expected['objects'] for view in row['views']}
        assert len(cameras) == 2 and views == cameras, views

        metrics.update(stale_samples=0, rejected_completions=0, max_age_s=0.,
                       bad_static_publications=0, missing_static_samples=0)
        def observe():
            age = time.monotonic() - stamps.last_frame_at
            metrics['max_age_s'] = max(metrics['max_age_s'], age)
            if stamps.status != 'fresh' or age < 0:
                metrics['stale_samples'] += 1

        # Inspect every accepted static publication and sample visibility between them.
        started = time.monotonic()
        count = updater.update_count
        while time.monotonic() - started < 3.:
            previous = updater.update_count
            await kit.next_update_async()
            observe()
            if not model.visible_objects():
                metrics['missing_static_samples'] += 1
            if updater.update_count != previous:
                result = score(snapshot(model))
                if not result['passed'] or [r.get('id') for r in result['objects']] != ids:
                    metrics['bad_static_publications'] += 1
        metrics['static_publications'] = updater.update_count - count

        accepts = updater.accepts
        def count_rejections(*args):
            accepted = accepts(*args)
            if not accepted:
                metrics['rejected_completions'] += 1
            return accepted

        worker = bundle.observation_runtime._semantic_worker
        errors = worker.health['errors']
        count = updater.update_count
        start_sim = bundle.world.current_time
        with patch.object(updater, 'accepts', side_effect=count_rejections):
            deadline = time.monotonic() + 90.
            while bundle.world.current_time - start_sim < 12.:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Incomplete 12-second simulation window')
                await kit.next_update_async()
                observe()
        metrics['window_publications'] = updater.update_count - count
        metrics['worker_errors'] = worker.health['errors'] - errors

        # Keep the original occlusion challenge even if stale intervals already failed the static test.
        sphere_id = ids[list(TRUTH).index('LargeSphere')]
        await until(lambda: stamps.status == 'fresh' and score(snapshot(model))['passed'],
                    'No fresh geometry to plan the approach', timeout=5.)
        planned = bundle.runtime.registry.get('pick').grasp_planner.plan(model.require(sphere_id))
        assert planned.ok, planned
        home = bundle.backend.get_end_effector_pose()
        pre = planned.plan.pre_grasp
        above = pre.translated([0, 0, .12])
        center = TRUTH['LargeSphere'][1]
        metrics['motion'] = {}
        for label, target in [('approach', above), ('pregrasp', pre), ('retreat', above), ('home', home)]:
            row = metrics['motion'][label] = dict(samples=0, missing=0, invalid_geometry=0, extra_tracks=0)
            move = asyncio.create_task(asyncio.wait_for(bundle.backend.move_to_pose_async(target), 25.))
            try:
                settle_until = None
                while settle_until is None or time.monotonic() < settle_until:
                    await kit.next_update_async()
                    observe()
                    row['samples'] += 1
                    visible = model.visible_objects()
                    row['extra_tracks'] += int(len(visible) > 4)
                    obj = next((o for o in visible if o.object_id == sphere_id), None)
                    if obj is None:
                        row['missing'] += 1
                    elif (obj.class_name != 'sphere' or not obj.graspable or
                          np.linalg.norm(obj.pose.position - center) > .010):
                        row['invalid_geometry'] += 1
                    if move.done() and settle_until is None:
                        outcome = move.result()
                        assert outcome.ok, outcome.message
                        row['tcp_error_mm'] = 1000*float(np.linalg.norm(
                            bundle.backend.get_end_effector_pose().position - target.position))
                        settle_until = time.monotonic() + 2.
            finally:
                if not move.done():
                    move.cancel()
                    await asyncio.gather(move, return_exceptions=True)

        assert metrics['static_publications'] >= 2 and metrics['window_publications'] > 0
        assert not any(metrics[k] for k in ('stale_samples', 'bad_static_publications',
                       'missing_static_samples', 'worker_errors', 'rejected_completions')), (
                           'Geometry or continuous freshness failed; see recorded measurements')
        assert all(r['samples'] and not (r['missing'] or r['invalid_geometry'] or r['extra_tracks'])
                   for r in metrics['motion'].values()), metrics['motion']
    finally:
        bundle.close()


if __name__ == '__main__':
    raise SystemExit(run_scene('multiview_perception_final.usda', evaluate))
