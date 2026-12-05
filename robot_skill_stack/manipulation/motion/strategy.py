"""Motion execution stays behind the existing manipulation backend API.

Direct RMPflow executes Cartesian goals. Global RRT plans against a frozen
world and executes Lula's validated joint-space trajectory. Both keep the
existing backend and skill contracts; global collision validation is sampled.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TYPE_CHECKING

from robot_skill_stack.common.types import Pose
from robot_skill_stack.manipulation.backend import BackendResult

if TYPE_CHECKING:
    from robot_skill_stack.world.spatial_mapping import MappingService


class MotionStrategy(Protocol):
    """One selected strategy executes on the backend's owning context.

    Cancellation propagates to the caller after normal arm cleanup. A carrying
    motion checks grasp state after each control update, before completion.
    """
    async def move_to_pose_async(
        self,
        target: Pose,
        position_tolerance: float | None = None,
        orientation_tolerance: float | None = None,
        grasp_check: Callable[[], BackendResult | None] | None = None,
    ) -> BackendResult:
        ...


# The backend is constructed before the observation runtime binds its mapping service.
MappingSourceProvider = Callable[[], 'MappingService | None']
