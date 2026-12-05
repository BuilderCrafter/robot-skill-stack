from __future__ import annotations

from typing import Protocol

from robot_skill_stack.common.types import Pose
from robot_skill_stack.manipulation.placement.types import PlacementResult
from robot_skill_stack.world.model.entities import WorldObject


class PlacementPlanner(Protocol):
    """Evaluate a held object's target before PlaceSkill commands any motion."""

    def evaluate(
        self,
        obj: WorldObject,
        target: Pose,
    ) -> PlacementResult:
        ...
