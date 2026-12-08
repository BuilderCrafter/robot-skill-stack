from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.usd
from isaacsim.core.api import World

from robot_skill_stack.integrations.isaac.config import SceneConfig, load_scene_config
from robot_skill_stack.integrations.isaac.manipulation.factory import create_backend, create_robot
from robot_skill_stack.integrations.isaac.manipulation.franka_backend import IsaacFrankaBackend
from robot_skill_stack.integrations.isaac.observation_runtime import ObservationRuntime
from robot_skill_stack.integrations.isaac.runtime_lifecycle import construct_world_deferred
from robot_skill_stack.integrations.isaac.world.factory import create_source
from robot_skill_stack.manipulation.grasping import SimplePrimitiveGraspPlanner
from robot_skill_stack.manipulation.placement import OccupancyPlacementPlanner
from robot_skill_stack.manipulation.skills.home import HomeSkill
from robot_skill_stack.manipulation.skills.move_to_pose import MoveToPoseSkill
from robot_skill_stack.manipulation.skills.pick import PickSkill
from robot_skill_stack.manipulation.skills.place import PlaceSkill
from robot_skill_stack.runtime.registry import SkillRegistry
from robot_skill_stack.runtime.runtime import RobotRuntime
from robot_skill_stack.world.model import WorldModel, WorldModelUpdater
from robot_skill_stack.world.spatial_mapping import MappingService


def _close_components(backend: IsaacFrankaBackend | None, observations: ObservationRuntime):
    try:
        if backend is not None:
            backend.close()
    finally:
        observations.close()


@dataclass
class IsaacRuntimeBundle:
    world: World
    backend: IsaacFrankaBackend
    runtime: RobotRuntime
    config: SceneConfig
    observation_runtime: ObservationRuntime
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def spatial_mapping(self) -> MappingService:
        return self.observation_runtime.spatial_mapping

    @property
    def world_updater(self) -> WorldModelUpdater:
        return self.observation_runtime.updater

    @property
    def world_model(self) -> WorldModel:
        return self.runtime.world_model

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            _close_components(self.backend, self.observation_runtime)
        finally:
            if getattr(self.world, '_robot_skill_stack_bundle', None) is self:
                self.world._robot_skill_stack_bundle = None


_BUILDING = False


def _validate_environment(config: SceneConfig):
    if (config.world.provider in ("perception", "multi_view") or
            config.spatial_mapping.source == 'rgbd'):
        major = int(np.__version__.split(".", 1)[0])
        if major >= 2:
            raise RuntimeError(
                "Perception requires repo-local numpy==1.26.4, but "
                f"NumPy {np.__version__} was loaded from {np.__file__}. "
                "Install .deps and launch Isaac through ./run_isaac_sim.sh."
            )


def _validate_stage(config: SceneConfig):
    stage = omni.usd.get_context().get_stage()
    missing = [path for path in dict.fromkeys(config.required_prims) if not stage.GetPrimAtPath(path).IsValid()]
    if missing:
        raise RuntimeError(f"Missing prims in current stage: {missing}")


async def _build_runtime(
    profile_path: str | Path,
) -> IsaacRuntimeBundle:
    config = load_scene_config(profile_path)
    _validate_environment(config)
    _validate_stage(config)

    world = World.instance()
    if world is None:
        world = construct_world_deferred(World, stage_units_in_meters=1.0)
    if world.get_physics_context() is None:
        await world.initialize_simulation_context_async()

    previous = getattr(world, '_robot_skill_stack_bundle', None)
    if previous is not None:
        if previous.runtime.busy or previous.world_model.held_object_id is not None:
            raise RuntimeError('Finish the active skill and release the held object before replacing the runtime')
        previous.close()
    robot = create_robot(world, config.robot)

    await world.reset_async()
    if not world.is_playing():
        await world.play_async()

    app = omni.kit.app.get_app()
    for _ in range(30):
        await app.next_update_async()

    provider = await create_source(config)
    try:
        model = WorldModel()
        updater = WorldModelUpdater(model, provider, stale_object_ttl=config.world.stale_object_ttl)
        observations = ObservationRuntime(world, config, updater)
    except BaseException as exc:
        try:
            provider.close()
        except Exception as cleanup:
            exc.add_note(f'Semantic source cleanup also failed: {cleanup}')
        raise
    backend = None
    try:
        # Capture Home before initializing mapping. Global motion resolves the service at request time.
        mapping_source_provider = lambda: observations.spatial_mapping
        backend, gripper = create_backend(world, robot, config.robot,
            motion=config.motion, mapping_source_provider=mapping_source_provider)
        if (config.motion.strategy == 'global' and config.visualization.enabled
                and config.visualization.motion.planned_path):
            def begin_path_preview():
                if observations.showcase is not None:
                    return observations.showcase.begin_path(observations.spatial_mapping)

            backend.motion_strategy.begin_path_preview = begin_path_preview

        planner = SimplePrimitiveGraspPlanner(
            gripper=gripper,
            support_plane_z=config.scene.support_plane_z,
            world_model=model,
            current_pose=backend.get_end_effector_pose,
            pose_reachable=backend.check_reachability,
        )

        registry = SkillRegistry()
        registry.register(MoveToPoseSkill(backend, model))
        registry.register(HomeSkill(backend, model))
        placement_planner = OccupancyPlacementPlanner(mapping_source_provider)

        if config.visualization.enabled and config.visualization.mapping.placement_candidates:
            from robot_skill_stack.visualization.mapping import PlacementPreview

            def show_decision(target, result):
                if observations.showcase is not None:
                    observations.showcase.placement(observations.spatial_mapping.generation, target, result)

            placement_planner = PlacementPreview(placement_planner, show_decision)

        registry.register(PickSkill(backend, model, planner))
        registry.register(PlaceSkill(backend, model, placement_planner))

        bundle = IsaacRuntimeBundle(world, backend, RobotRuntime(registry, model), config, observations)
        await observations.start(app)
        world._robot_skill_stack_bundle = bundle
        return bundle
    except BaseException as exc:
        try:
            _close_components(backend, observations)
        except Exception as cleanup:
            exc.add_note(f'Runtime cleanup also failed: {cleanup}')
        raise


async def build_runtime(profile_path: str | Path) -> IsaacRuntimeBundle:
    global _BUILDING
    if _BUILDING:
        raise RuntimeError('Runtime initialization is already in progress')
    _BUILDING = True
    try:
        # Leave the button/draw callback before initializing simulator resources.
        await omni.kit.app.get_app().next_update_async()
        return await _build_runtime(profile_path)
    finally:
        _BUILDING = False
