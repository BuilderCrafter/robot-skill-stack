"""Cooperative manipulation backend for SDK-free skill and runtime tests."""
import asyncio

from robot_skill_stack.common.types import GripperState, Pose
from robot_skill_stack.manipulation.backend import BackendResult, GripperFeedback, ManipulationBackend


class FakeAsyncBackend(ManipulationBackend):
    is_ready = True
    grasp_min_width, grasp_max_width = .005, .075

    def __init__(self):
        self.ee = Pose(
            [0.45, 0.0, 0.2],
            [0.0, 0.0, 1.0, 0.0],
        )
        self.async_calls = 0
        self.closed = False

    def check_reachability(self, target):
        return True

    def get_end_effector_pose(self):
        return self.ee

    def gripper_feedback(self):
        return GripperFeedback(
            GripperState.HELD if self.closed else GripperState.FREE, .05 if self.closed else 0.,
            details={"estimated_width_m": 0.05},
        )

    async def move_to_pose_async(self, target, **kwargs):
        await asyncio.sleep(0)
        self.async_calls += 1
        self.ee = target
        if kwargs.get('grasp_check'):
            for _ in range(3):
                failure = kwargs['grasp_check']()
                if failure is not None:
                    return failure
        return BackendResult(True)

    async def open_gripper_async(self):
        await asyncio.sleep(0)
        self.async_calls += 1
        self.closed = False
        return BackendResult(True)

    async def close_gripper_async(self, width=None):
        await asyncio.sleep(0)
        self.async_calls += 1
        self.closed = True
        return BackendResult(True)

    async def home_async(self, name="home", *, grasp_check=None):
        await asyncio.sleep(0)
        self.async_calls += 1
        if grasp_check:
            for _ in range(3):
                failure = grasp_check()
                if failure is not None:
                    return failure
        return BackendResult(
            True,
            f"Robot reached named pose '{name}'.",
        )
