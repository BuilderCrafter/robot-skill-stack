"""Isaac ownership of semantic observations and spatial mapping."""
from dataclasses import replace
import threading
import time

from robot_skill_stack.integrations.isaac.config import SceneConfig
from robot_skill_stack.integrations.isaac.runtime_lifecycle import PhysicsCallbackScope, warm_cameras
from robot_skill_stack.runtime.process_worker import ProcessWorker
from robot_skill_stack.world.model import WorldModelUpdater
from robot_skill_stack.world.common.shared_frames import SharedFramePool
from robot_skill_stack.world.spatial_mapping import MappingInput, MappingService, ObstacleExtractionSettings


class ObservationRuntime:
    """Run ground truth on physics steps and camera/mapping acquisition on Kit updates."""

    def __init__(self, world, config: SceneConfig, updater: WorldModelUpdater):
        self.world, self.config, self.updater = world, config, updater
        self.spatial_mapping: MappingService | None = None
        self.pool = self.robot_filter = self._semantic_worker = None
        self.showcase = None
        self._owned_cameras = []
        self._owner = threading.get_ident()
        self._subscription = self._timeline_subscription = None
        self._state = 'new'
        self._simulation_time = None
        self._filter_needs_resume = False
        self._semantic_skew = config.multi_view.max_skew if config.world.provider == 'multi_view' else .025
        self._physics = None if config.semantic_camera_paths else PhysicsCallbackScope(world)
        hz = config.world.update_hz or (5. if config.semantic_camera_paths else None)
        self._semantic_period = 1/hz if hz else None
        self._elapsed = self._semantic_due = self._mapping_due = 0.
        settings = config.mapping_settings
        self._extract_obstacles = config.motion.strategy == 'global' or settings.extract_obstacles
        self._mapping_period = 1/(settings.update_hz or 2.)
        self._shared_cameras = (settings.source == 'rgbd' and
            bool(set(config.semantic_camera_paths) & set(settings.camera_prim_paths)))

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError('Observation runtime must be accessed on its Kit owning thread')

    async def start(self, app) -> None:
        """Finish hardware acquisition before registering any observation callbacks."""
        self._assert_owner()
        if self._state != 'new':
            raise RuntimeError(f'Cannot start a {self._state} observation runtime')
        self._state = 'started'
        await self._prepare_sources(app)
        if self.config.visualization.enabled and self._playing:
            self._start_showcase()
        if self._physics is not None:
            self.updater.update()
            self._physics.add_physics_callback('world_model_updater', self._on_physics)

        import omni.timeline
        self._subscription = app.get_update_event_stream().create_subscription_to_pop(
            self._on_update, name='robot_skill_stack_observations')
        # Catch Stop and Play even when both occur between Kit updates.
        self._timeline_subscription = omni.timeline.get_timeline_interface().get_timeline_event_stream().create_subscription_to_pop(
            self._on_timeline, name='robot_skill_stack_observation_lifecycle')

    async def _prepare_sources(self, app) -> None:
        """Borrow semantic cameras and own only the additional mapping cameras."""
        import omni.usd
        from .world.multiview import IsaacMultiViewCamera

        config, provider = self.config, self.updater.provider
        settings = config.mapping_settings
        cameras = {}
        if config.semantic_camera_paths:
            cameras.update(provider.rig.cameras if config.world.provider == 'multi_view'
                           else {config.perception.camera_prim_path: provider.camera})
        if settings.source == 'rgbd':
            for path in settings.camera_prim_paths:
                if path in cameras:
                    continue
                camera = IsaacMultiViewCamera(path, name=f'mapping_camera_{len(self._owned_cameras)}')
                self._owned_cameras.append(camera)
                camera.initialize(semantic_segmentation=False)
                cameras[path] = camera
            if self._owned_cameras:
                await warm_cameras(app)
        if cameras:
            self.pool = SharedFramePool(cameras, token_reader=IsaacMultiViewCamera.get_frame_token)
        self.stage = omni.usd.get_context().get_stage()
        options = {}
        if self._extract_obstacles:
            options['obstacle_settings'] = ObstacleExtractionSettings(max_obstacles=settings.max_obstacles,
                support_plane_z=config.scene.support_plane_z)
        if config.motion.strategy == 'global' and settings.obstacle_representation == 'reconstructed':
            options['reconstruction_scene'] = config.scene
        self.spatial_mapping = MappingService(settings, worker_factory=ProcessWorker, **options)
        if settings.source == 'rgbd' and settings.automatic_robot_filter:
            from .spatial_mapping.robot_filter import IsaacRobotSelfFilter
            self.robot_filter = IsaacRobotSelfFilter(self.stage, config.robot.prim_path,
                pose_tolerance=settings.robot_pose_tolerance)
        self._playing = self.world.is_playing()
        if config.semantic_camera_paths:
            self._semantic_worker = ProcessWorker(provider.processor.compute, name='semantic-observations')

    def _on_physics(self, step_size: float) -> None:
        if self._state == 'closed':
            return
        try:
            if self._semantic_period is not None:
                self._elapsed += step_size
                if self._elapsed < self._semantic_period - 1e-9:
                    self.updater.cleanup()
                    return
                self._elapsed = max(0., self._elapsed - self._semantic_period)
            self.updater.update()
        except Exception as exc:
            self.updater.health.error = f'{type(exc).__name__}: {exc}'

    def _start_showcase(self):
        from robot_skill_stack.visualization.runtime import Showcase
        self.showcase = Showcase.start(self.config.visualization, self.config.world.provider,
            self.config.semantic_camera_paths, self.config.mapping_settings.source == 'rgbd', self._extract_obstacles,
            global_motion=self.config.motion.strategy == 'global')

    def _on_timeline(self, event) -> None:
        if self._state == 'closed':
            return
        import omni.timeline
        if event.type == int(omni.timeline.TimelineEventType.STOP):
            self._transition(False)
        elif event.type == int(omni.timeline.TimelineEventType.PLAY):
            self._transition(True)

    def _transition(self, playing: bool) -> None:
        if playing == self._playing:
            return
        self._playing = playing
        if self.showcase is not None:
            self.showcase.close()
            self.showcase = None
        if playing and self.config.visualization.enabled:
            self._start_showcase()
        self._simulation_time = None
        self._semantic_due = self._mapping_due = 0.
        if self._semantic_worker is not None:
            self._semantic_worker.invalidate()  # The worker owns the timeline epoch.
        self.spatial_mapping.reset()
        if self.pool is not None:
            self.pool.reset()
            if playing:
                for camera in self.pool.cameras.values():
                    camera.reset_clock()
        if self.robot_filter is not None:
            self.robot_filter.reset_history()
            self._filter_needs_resume = playing
        self.updater.note_failure('Timeline restarted; waiting for fresh observations' if playing else 'Simulation stopped')

    def _on_update(self, event=None) -> None:
        if self._state == 'closed':
            return
        try:
            self.tick()
        except Exception as exc:
            if self._semantic_worker is not None:
                self._semantic_worker.invalidate()
                self.updater.note_failure(exc)
            self.spatial_mapping.note_source_failure(exc)
        if self.showcase is not None:
            self.showcase.update_mapping(self.spatial_mapping)

    def tick(self) -> None:
        """Acquire due inputs before polling, so source failures invalidate older work."""
        self._assert_owner()
        if self._state == 'closed' or self.spatial_mapping is None:
            return
        import omni.usd
        current_stage = omni.usd.get_context().get_stage()
        if self.stage is not None and current_stage != self.stage:
            raise RuntimeError('Active stage changed; reinitialize the runtime')
        self._transition(bool(self.world.is_playing()))
        if not self._playing:
            return
        simulation_time = self.world.current_time
        if self._simulation_time is not None and simulation_time < self._simulation_time:
            self._transition(False)
            self._transition(True)
        self._simulation_time = simulation_time
        now = time.monotonic()
        self.updater.cleanup(now)
        # Admission errors below install a barrier BEFORE an older completed
        # success is polled, so it cannot clear the newly reported failure.
        if self.pool is not None:
            self.pool.begin_update()
        mapping_ready = True
        if self.robot_filter is not None and not self._filter_needs_resume:
            error = self.robot_filter.source_error
            if error is not None:
                self.spatial_mapping.note_source_failure(error)
                mapping_ready = False
        semantic_due = self._semantic_worker is not None and now >= self._semantic_due
        if semantic_due:
            self._semantic_due = self._deadline(self._semantic_due, now, self._semantic_period)
            self._acquire_semantic()
        # Shared cameras use the same acquisition on a semantic update.
        if (mapping_ready and now >= self._mapping_due and
                (not self._shared_cameras or semantic_due)):
            self._mapping_due = self._deadline(self._mapping_due, now, self._mapping_period)
            self._acquire_mapping()
        self._publish_semantic()
        if mapping_ready:
            self.spatial_mapping.poll(now=time.monotonic())

    @staticmethod
    def _deadline(previous, now, period):
        # No catch-up burst after a long pause, and no accumulated cadence drift.
        return now+period if previous <= 0 or now-previous >= period else previous+period

    def _acquire_semantic(self) -> None:
        try:
            frames = self.pool.batch('semantic', self.config.semantic_camera_paths, max_skew=self._semantic_skew,
                                     simulation_time=self._simulation_time)
            if frames is None:
                return
            if self.showcase is not None:
                self.showcase.frames(frames)
            prepared = self.updater.provider.acquire(frames=frames)
            if prepared is not None:
                if self.showcase is not None:
                    period = self.showcase.fused_preview_period()
                    if period is not None:
                        prepared = replace(prepared, fused_preview_period=period)
                revision = self.updater.world_model.observation_context().revision
                self._semantic_worker.submit(prepared, tag=revision)
        except Exception as exc:
            self._semantic_worker.invalidate()
            self.updater.note_failure(exc)

    def _publish_semantic(self) -> None:
        if self._semantic_worker is None:
            return
        completed = self._semantic_worker.poll()
        if completed is None:
            return
        if completed.error is not None:
            self.updater.note_failure(completed.error)
            return
        revision, result = completed.tag, completed.value
        if not self.updater.accepts(result.timestamp, revision):
            return
        # Context admission, association and publication stay on the owner, with no awaits.
        try:
            batch = self.updater.provider.associate(result, context=self.updater.world_model.observation_context())
            self.updater.publish(batch, context_revision=revision)
            if self.showcase is not None and self.updater.health.last_frame_at == result.timestamp:
                self.showcase.result(result)
        except Exception as exc:
            self.updater.note_failure(exc)

    def _acquire_mapping(self) -> None:
        service = self.spatial_mapping
        settings = self.config.mapping_settings
        try:
            if settings.source == 'ground_truth':
                from .spatial_mapping.ground_truth import prepare_ground_truth
                prepared = prepare_ground_truth(self.stage,
                    excluded_paths=settings.excluded_prim_paths, clock=time.monotonic)
                payload = MappingInput(generation=service.generation, ground_truth=prepared)
            else:
                frames = self.pool.batch('mapping', settings.camera_prim_paths,
                    max_skew=settings.max_skew, simulation_time=self._simulation_time)
                if frames is None:
                    service.note_no_frame()
                    return
                if self.showcase is not None:
                    self.showcase.frames(frames, mapping=True)
                if self.robot_filter is not None and self._filter_needs_resume:
                    self.robot_filter.rebind_after_play()
                    self._filter_needs_resume = False
                snapshots = None if self.robot_filter is None else self.robot_filter.prepare(frames)
                payload = MappingInput(generation=service.generation, frames=frames,
                                       robot_snapshots=snapshots)
            service.submit(payload)
        except Exception as exc:
            service.note_source_failure(exc)

    def close(self) -> None:
        self._assert_owner()
        if self._state == 'closed':
            return
        self._state = 'closed'
        self._subscription = self._timeline_subscription = None
        failures = []
        if self._physics is not None:
            try:
                self._physics.remove_physics_callback('world_model_updater')
            except Exception as exc:
                failures.append(exc)
        resources = [self.showcase, self._semantic_worker, self.spatial_mapping, self.robot_filter,
                     self.pool, *reversed(self._owned_cameras), self.updater]
        for resource in resources:
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    failures.append(exc)
        if failures:
            first, *remaining = failures
            for error in remaining:
                first.add_note(f'Additional observation cleanup failure: {error}')
            raise first
