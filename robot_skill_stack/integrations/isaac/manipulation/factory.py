"""Explicit Isaac robot selection; SDK construction order is owned by bootstrap."""
from __future__ import annotations

from typing import TYPE_CHECKING

import omni.usd
from isaacsim.robot.manipulators.examples.franka import Franka
from pxr import PhysxSchema, Usd

from robot_skill_stack.integrations.isaac.config import MotionConfig, RobotConfig
from robot_skill_stack.integrations.isaac.manipulation.franka_backend import IsaacFrankaBackend
from robot_skill_stack.manipulation.backend import ManipulationBackend
from robot_skill_stack.manipulation.grasping.types import ParallelJawGripperSpec
from robot_skill_stack.manipulation.motion import MappingSourceProvider, MotionStrategy

if TYPE_CHECKING:
    from isaacsim.core.api import World


FRANKA_SOLVER_POSITION_ITERATIONS = 255


def create_robot(world: World, config: RobotConfig) -> Franka:
    """Create or reuse Franka and set its session accuracy before the physics reset."""
    if config.backend != 'franka':
        raise ValueError(f'Unsupported robot backend: {config.backend}')
    robot = world.scene.get_object('franka')
    if robot is None:
        robot = world.scene.add(Franka(prim_path=config.prim_path, name='franka'))
    elif robot.prim_path != config.prim_path:
        raise RuntimeError('Robot prim changed; restart Isaac before changing robot setups')

    context = world.get_physics_context()
    solver = context.get_solver_type()
    if solver == 'PGS':
        return robot
    if solver != 'TGS':
        raise ValueError(f'Unsupported Franka physics solver: {solver!r}')

    stage = omni.usd.get_context().get_stage()
    position = stage.GetPrimAtPath(config.prim_path).GetAttribute('physxArticulation:solverPositionIterationCount')
    requested = max(FRANKA_SOLVER_POSITION_ITERATIONS, position.Get())
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(context.prim_path))
    maximum = scene.GetMaxPositionIterationCountAttr().Get()
    if requested > maximum:
        raise RuntimeError(f'Franka requires {requested} TGS position iterations, physics scene permits {maximum}')
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if not position.Set(requested) or position.Get() != requested:
            raise RuntimeError(f'Could not set Franka TGS position iterations to {requested}')
    return robot


def create_backend(world: World, robot: Franka, config: RobotConfig, *, motion: MotionConfig | None = None,
                   mapping_source_provider: MappingSourceProvider | None = None
                   ) -> tuple[ManipulationBackend, ParallelJawGripperSpec]:
    """Validate strategy settings before SDK construction; resolve global maps later."""
    if config.backend != 'franka':
        raise ValueError(f'Unsupported robot backend: {config.backend}')
    selected = MotionConfig() if motion is None else motion
    if not isinstance(selected, MotionConfig):
        selected = MotionConfig(**vars(selected))
    if selected.strategy == 'global' and not callable(mapping_source_provider):
        raise ValueError('Global motion requires enabled Spatial Mapping access')

    def strategy_factory(backend: IsaacFrankaBackend) -> MotionStrategy:
        if selected.strategy == 'global':
            from .motion.global_rrt import GlobalRrtStrategy
            return GlobalRrtStrategy(backend, mapping_source_provider=mapping_source_provider,
                seed=selected.rrt_seed, max_iterations=selected.rrt_max_iterations,
                collision_model=selected.global_collision_model)
        from .motion.direct import DirectRmpflowStrategy
        return DirectRmpflowStrategy(backend)

    backend = IsaacFrankaBackend(
        world=world, robot=robot, position_tolerance=.01,
        orientation_tolerance=.05, max_motion_steps=1000,
        strategy_factory=strategy_factory,
    )
    # Franka geometry belongs to its adapter construction, not scene tuning.
    gripper = ParallelJawGripperSpec(max_width=backend.grasp_max_width,
                                    min_width=backend.grasp_min_width, open_width=.080)
    return backend, gripper
