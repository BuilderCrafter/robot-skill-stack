"""One headless native process per workload and Franka solver setting."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np

from tests.support import global_native as fixture


def solver_counts(stage):
    prim = stage.GetPrimAtPath('/Franka')
    return [int(prim.GetAttribute('physxArticulation:solver'+kind+'IterationCount').Get())
            for kind in ('Position', 'Velocity')]


def actor_counts():
    from omni.isaac.dynamic_control import _dynamic_control
    api = _dynamic_control.acquire_dynamic_control_interface()
    props = api.get_articulation_properties(api.get_articulation('/Franka'))
    return [int(props.solver_position_iteration_count), int(props.solver_velocity_iteration_count)]


def controls(bundle, stage):
    from pxr import PhysxSchema
    world, robot = bundle.world, bundle.backend.robot
    context = world.get_physics_context()
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(context.prim_path))
    return dict(usd=solver_counts(stage), actor=actor_counts(), solver=context.get_solver_type(),
                scene_limits=[getattr(scene, 'Get'+bound+axis+'IterationCountAttr')().Get()
                              for axis in ('Position', 'Velocity') for bound in ('Min', 'Max')],
                gpu_dynamics=scene.GetEnableGPUDynamicsAttr().Get(), dt=world.get_physics_dt(),
                render_dt=world.get_rendering_dt(), start_q=robot.get_joint_positions(),
                dof_properties_sha256=hashlib.sha256(robot.dof_properties.tobytes()).hexdigest(),
                home=fixture.serial(bundle.backend.named_poses['home']))


def percentiles(values):
    return np.percentile(values, [50, 95]).tolist() if len(values) else [None, None]


def physics_only(world):
    """Separate the stationary CPU physics loop from headless Kit rendering."""
    for _ in range(240):
        world.step(render=False)
    windows = []
    for _ in range(3):
        step, sim = world.current_time_step_index, world.current_time
        start = last = time.perf_counter()
        intervals = []
        for _ in range(2400):
            world.step(render=False)
            now = time.perf_counter()
            intervals.append((now-last)*1000)
            last = now
        windows.append(dict(steps_s=(world.current_time_step_index-step)/(last-start),
                            sim_s_s=(world.current_time-sim)/(last-start), step_ms=percentiles(intervals)))
    return windows


async def performance(bundle, loaded):
    import omni.kit.app
    import psutil
    world, runtime, updater = bundle.world, bundle.observation_runtime, bundle.world_updater
    app = omni.kit.app.get_app()
    if not loaded:
        updater.stop()
    warm = time.monotonic() + (12 if loaded else 4)
    while time.monotonic() < warm:
        await app.next_update_async()
    workers = {} if not loaded else dict(semantic=runtime._semantic_worker, mapping=bundle.spatial_mapping._worker)
    durations = {name: [] for name in workers}
    ages = {name: [] for name in workers}
    cameras, misses, rejects = Counter(), Counter(), Counter()
    last_tokens = {}
    visible, semantic_stale, mapping_stale = [], [], []
    def counts():
        return {name: dict(worker.health) for name, worker in workers.items()}
    def publications():
        return dict(semantic=updater.update_count, mapping=bundle.spatial_mapping.health['published'])
    def timed_poll(name, poll):
        def observed(*args, **kwargs):
            job = poll(*args, **kwargs)
            if job is not None:
                durations[name].append(job.duration*1000)
            return job
        return observed

    intervals = []
    with ExitStack() as stack, tempfile.TemporaryFile(mode='w+') as gpu_samples:
        if loaded:
            for name, worker in workers.items():
                stack.enter_context(patch.object(worker, 'poll', timed_poll(name, worker.poll)))
            batch, accepts = runtime.pool.batch, updater.accepts
            def observed_batch(consumer, *args, **kwargs):
                result = batch(consumer, *args, **kwargs)
                if result is None:
                    misses[consumer] += 1
                else:
                    for frame in result:
                        if last_tokens.get(frame.camera_id) != frame.token:
                            cameras[frame.camera_id] += 1
                            last_tokens[frame.camera_id] = frame.token
                return result
            def admitted(*args, **kwargs):
                ok = accepts(*args, **kwargs)
                rejects['semantic'] += int(not ok)
                return ok
            stack.enter_context(patch.object(runtime.pool, 'batch', observed_batch))
            stack.enter_context(patch.object(updater, 'accepts', admitted))
            original_poll = bundle.spatial_mapping.poll
            def mapping_poll(*args, **kwargs):
                done = original_poll(*args, **kwargs)
                if done is not None:
                    rejects['mapping'] += int(not done.accepted)
                return done
            stack.enter_context(patch.object(bundle.spatial_mapping, 'poll', mapping_poll))
        gpu = None
        if shutil.which('nvidia-smi'):
            gpu = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits',
                                    '--loop=1'], stdout=gpu_samples, stderr=subprocess.DEVNULL)
            stack.callback(gpu.wait)
            stack.callback(gpu.terminate)
        p = psutil.Process()
        processes = [p, *[psutil.Process(w.health['pid']) for w in workers.values() if w.health.get('pid')]]
        def cpu(proc):
            stat = proc.cpu_times()
            return stat.user + stat.system
        first_cpu = [cpu(proc) for proc in processes]
        before = counts()
        first_pub = last_pub = publications() if loaded else {}
        t0 = last = time.monotonic()
        step0, sim0 = world.current_time_step_index, world.current_time
        next_health = last
        while last-t0 < (18 if loaded else 10):
            await app.next_update_async()
            now = time.monotonic()
            intervals.append((now-last)*1000)
            last = now
            if loaded:
                current = publications()
                for name in workers:
                    if current[name] != last_pub[name]:
                        stamp = (updater.health.last_frame_at if name == 'semantic'
                                 else bundle.spatial_mapping.snapshot().timestamp)
                        ages[name].append((now-stamp)*1000)
                last_pub = current
                if now >= next_health:
                    visible.append(len(bundle.world_model.visible_objects()))
                    semantic_stale.append(updater.health.status != 'fresh')
                    mapping_stale.append(not bundle.spatial_mapping.health['fresh'])
                    next_health = now+.2
        wall = last-t0
        steps, sim = world.current_time_step_index-step0, world.current_time-sim0
        cpus = [100*(cpu(proc)-start)/wall for proc,start in zip(processes, first_cpu)]
        if gpu is not None:
            gpu.terminate()
            gpu.wait()
        gpu_samples.seek(0)
        gpu_values = [int(s) for s in gpu_samples if s.strip().isdigit()]
        row = dict(wall_s=wall, steps=steps, sim_s=sim, steps_s=steps/wall, sim_s_s=sim/wall,
                   kit_hz=len(intervals)/wall, kit_ms=percentiles(intervals),
                   main_cpu_pct=cpus[0], worker_inclusive_cpu_pct=sum(cpus),
                   main_rss_mib=p.memory_info().rss/2**20, gpu_pct=np.mean(gpu_values) if gpu_values else None)
        if loaded:
            after = counts()
            keys = ('submitted','completed','delivered','replaced','discarded','errors')
            row.update(camera_batches=dict(cameras), incomplete_batches=dict(misses), rejected=dict(rejects),
                workers={k:{field:after[k][field]-before[k][field] for field in keys} for k in workers},
                publications={k:last_pub[k]-first_pub[k] for k in workers},
                work_ms={k:percentiles(v) for k,v in durations.items()}, age_ms={k:percentiles(v) for k,v in ages.items()},
                health_samples=len(visible), visible_counts=dict(Counter(visible)),
                semantic_unfresh_pct=100*np.mean(semantic_stale), mapping_unfresh_pct=100*np.mean(mapping_stale))
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', choices=('idle','loaded','cube','integrated','global','rgbd','open_home'))
    parser.add_argument('setting', choices=('A','B'))
    parser.add_argument('result', type=Path)
    parser.add_argument('--physics-control', action='store_true', help='Add three unrendered idle windows')
    args = parser.parse_args()
    if args.result.exists():
        parser.error('Choose an unused result file')
    assert np.__version__ == '1.26.4'
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True})
    import omni.kit.app
    import omni.usd
    from pxr import Usd
    from isaacsim.core.utils.stage import open_stage, is_stage_loading
    from robot_skill_stack.integrations.isaac.bootstrap import build_runtime
    from tests.support.isaac_async import run_kit_coroutine
    from tests.support.spatial_mapping_runtime import runtime_profile

    row = dict(workload=args.workload, setting=args.setting)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    async def run(directory):
        if args.workload in ('global','rgbd','open_home'):
            from tests.isaac.solver_accuracy_motion import prepare_global
            stage, profile = prepare_global(app, directory, args.workload)
        else:
            scene = fixture.ROOT/'scenes/playground.usd' if args.workload == 'cube' else fixture.SCENE
            assert open_stage(str(scene))
            while is_stage_loading():
                await omni.kit.app.get_app().next_update_async()
            stage = omni.usd.get_context().get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            if args.workload in ('loaded','integrated'):
                profile = runtime_profile(directory)
                if args.workload == 'integrated':
                    stage.GetPrimAtPath('/World/FinalPerceptionObjects').SetActive(False)
                    stage.GetPrimAtPath('/World/Objects/Cube').SetActive(True)
            else:
                from tests.support.isaac_helpers import provider_profile
                profile = provider_profile(directory, 'ground_truth')
                if args.workload == 'idle':
                    # The physical playground cube is inactive in the four-object demo scene.
                    profile.write_text(profile.read_text().split('[ground_truth]')[0] +
                                       '[ground_truth]\nobjects_root="/World/FinalPerceptionObjects"\n')
        if args.workload in ('cube','integrated'):
            from tests.isaac.solver_accuracy_motion import enable_contact_reports
            enable_contact_reports(stage)
        row['authored'] = solver_counts(stage)
        if args.setting == 'B':
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                assert stage.GetPrimAtPath('/Franka').GetAttribute('physxArticulation:solverPositionIterationCount').Set(255)
        row['profile_sha256'] = hashlib.sha256(profile.read_bytes()).hexdigest()
        bundle = await build_runtime(profile)
        try:
            row['controls'] = controls(bundle, stage)
            expected = 255 if args.setting == 'B' else row['authored'][0]
            assert row['controls']['usd'] == row['controls']['actor'] == [expected, row['authored'][1]]
            if args.workload in ('idle','loaded'):
                row['performance'] = await performance(bundle, args.workload == 'loaded')
            else:
                from tests.isaac.solver_accuracy_motion import motions
                await motions(bundle, stage, args.workload, row)
            if args.physics_control and args.workload in ('idle','open_home'):
                bundle.world_updater.stop()
                row['pre_physics_speed_rad_s'] = np.max(abs(bundle.backend.robot.get_joint_velocities()[:7]))
                row['physics_only'] = physics_only(bundle.world)
            row['final_counts'] = [solver_counts(stage), actor_counts()]
            assert row['final_counts'] == [row['controls']['usd']]*2
        finally:
            bundle.close()
    try:
        with tempfile.TemporaryDirectory() as output:
            run_kit_coroutine(run(Path(output)), app)
    except Exception:
        row['error'] = traceback.format_exc()
    finally:
        args.result.write_text(json.dumps(fixture.serial(row), indent=2, allow_nan=False)+'\n')
        print('Solver accuracy result', args.result, row.get('error', 'captured'), flush=True)
        app.close()
    return int('error' in row)


if __name__ == '__main__':
    raise SystemExit(main())
