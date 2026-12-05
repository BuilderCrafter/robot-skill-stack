"""Cached USD robot meshes and exposure-matched PhysX poses for the mapping worker."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING

import numpy as np

from robot_skill_stack.world.common.camera import DepthFrame
from robot_skill_stack.world.spatial_mapping.robot_filter import (
    MeshInstance, RobotSnapshot, TriangleMesh,
)

if TYPE_CHECKING:
    from pxr import Gf, Usd


def _world_meters(matrix: Gf.Matrix4d, meters_per_unit: float) -> np.ndarray:
    """Transpose USD's row-vector matrix; vertices already use meters, translation does not."""
    result = np.asarray(matrix, dtype=float).T.copy()
    result[:3, 3] *= meters_per_unit
    return result


def _rigid_part(matrix: np.ndarray) -> np.ndarray:
    """Extract SVD rotation, leaving static stretch in the mesh-to-body map."""
    left, _, right = np.linalg.svd(matrix[:3, :3])
    rotation = left @ right
    if np.linalg.det(rotation) <= 0:
        raise ValueError('Mirrored rigid robot geometry is unsupported')
    result = matrix.copy()
    result[:3, :3] = rotation
    return result


def _pose_matrices(poses: np.ndarray, meters_per_unit: float) -> np.ndarray:
    """Own world transforms from PhysX XYZ positions and XYZW quaternions.

    Positions use stage units; output translations use meters and column vectors.
    """
    poses = np.asarray(poses, dtype=float)
    quaternions = poses[:, 3:]
    x, y, z, w = (quaternions / np.linalg.norm(quaternions, axis=1)[:, None]).T
    result = np.repeat(np.eye(4)[None], len(poses), axis=0)
    result[:, :3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)
    result[:, :3, 3] = poses[:, :3] * meters_per_unit
    return result


@dataclass(frozen=True)
class _Part:
    """Visible triangle mesh and its static placement within a rigid body."""
    rigid_path: str
    mesh: TriangleMesh
    local_to_rigid: np.ndarray


class IsaacRobotSelfFilter:
    """Cache the fixed robot model; match camera exposures to post-physics poses.

    Model edits require reinitialization. Stop/Play retains meshes but requires
    fresh poses. SDK access stays on the owner thread; prepared parts own their
    numerical data and can outlive this adapter in the mapping worker.
    """
    def __init__(self, stage: Usd.Stage, robot_prim_path: str, *, pose_tolerance: float = .01) -> None:
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager

        self._owner_thread = threading.get_ident()
        self.pose_tolerance = pose_tolerance
        self._history: deque[tuple[float, np.ndarray]] = deque(maxlen=256)
        self._capture_error: str | None = None
        self._closed = False
        self._parts = self._geometry(stage, robot_prim_path)
        self._manager = SimulationManager
        self._bind(self._manager.get_physics_sim_view())
        self._record()
        self._callback_id = self._manager.register_callback(
            self._post_step, IsaacEvents.POST_PHYSICS_STEP, order=100)

    def _geometry(self, stage: Usd.Stage, robot_prim_path: str) -> tuple[_Part, ...]:
        """Cache static, authored triangle meshes from the visible robot subtree."""
        from pxr import Usd, UsdGeom, UsdPhysics
        root = stage.GetPrimAtPath(robot_prim_path)
        if not root or not root.IsLoaded():
            raise RuntimeError(f'Robot prim is unavailable: {robot_prim_path}')
        meters_per_unit = self._meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        parts = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
            if not prim.IsActive() or not prim.IsDefined() or prim.IsAbstract():
                continue
            if not prim.IsLoaded():
                raise RuntimeError(f'Unloaded robot geometry: {prim.GetPath()}')
            if not prim.IsA(UsdGeom.Gprim):
                continue
            imageable = UsdGeom.Imageable(prim)
            if (imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or
                    imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                raise RuntimeError(f'Unsupported visible robot geometry: {prim.GetPath()}')
            mesh = UsdGeom.Mesh(prim)
            if (mesh.GetSubdivisionSchemeAttr().Get() != 'none' or
                    np.any(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) != 3)):
                raise ValueError(f'Robot mesh requires authored triangles: {prim.GetPath()}')
            vertices = np.asarray(mesh.GetPointsAttr().Get(), float) * meters_per_unit
            triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            triangles = np.delete(triangles, np.asarray(mesh.GetHoleIndicesAttr().Get(), int), axis=0)

            body = prim
            while body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f'Visible robot mesh has no rigid body: {prim.GetPath()}')
            rigid_world = _rigid_part(_world_meters(xforms.GetLocalToWorldTransform(body), meters_per_unit))
            mesh_world = _world_meters(xforms.GetLocalToWorldTransform(prim), meters_per_unit)
            parts.append(_Part(str(body.GetPath()), TriangleMesh(vertices, triangles),
                               np.linalg.inv(rigid_world) @ mesh_world))
        if not parts:
            raise RuntimeError(f'Robot has no visible meshes: {robot_prim_path}')
        return tuple(parts)

    def _bind(self, simulation_view) -> None:
        """Bind cached mesh bodies in the order returned by PhysX."""
        if simulation_view is None:
            raise RuntimeError('Waiting for an initialized physics view')
        paths = sorted({part.rigid_path for part in self._parts})
        view = simulation_view.create_rigid_body_view(paths)
        if sorted(view.prim_paths) != paths:
            raise RuntimeError('PhysX view does not match the cached robot rigid bodies')
        self._view, self._simulation_view = view, simulation_view
        self._body_indices = {path: i for i, path in enumerate(view.prim_paths)}

    def rebind_after_play(self) -> bool:
        """Refresh a replaced PhysX view without rebuilding meshes or sampling a pose."""
        self._assert_owner()
        if self._closed:
            raise RuntimeError('Robot self-filter is closed')
        try:
            current = self._manager.get_physics_sim_view()
            if current is not None and current is self._simulation_view:
                return False  # Pause retains its view; the runtime already reset history.
            self._bind(current)
        except Exception as exc:
            self._view = self._simulation_view = None
            self._history.clear()
            self._capture_error = str(exc)
            raise
        self.reset_history()
        return True

    def _record(self) -> None:
        """Convert each post-physics sample once; never retain a live tensor buffer."""
        timestamp = self._manager.get_simulation_time()
        matrices = _pose_matrices(self._view.get_transforms(), self._meters_per_unit)
        if self._history and timestamp < self._history[-1][0]:
            self._history.clear()
        if self._history and timestamp == self._history[-1][0]:
            self._history.pop()
        self._history.append((timestamp, matrices))
        self._capture_error = None

    def _post_step(self, step_dt: float) -> None:
        if self._closed or self._view is None:
            return
        try:
            self._record()
        except Exception as exc:
            self._history.clear()
            self._capture_error = str(exc)  # Never raise into the simulation loop.

    @property
    def source_error(self) -> str | None:
        """Cached failure for the publication barrier; no SDK reads."""
        return 'Robot self-filter is closed' if self._closed else self._capture_error

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Robot pose preparation requires its SDK owner thread')

    def reset_history(self) -> None:
        """Discard exposures from the previous simulation timeline."""
        self._assert_owner()
        self._history.clear()
        if self._view is not None:
            self._capture_error = None

    def prepare(self, frames: Sequence[DepthFrame]) -> dict[str, RobotSnapshot]:
        """Prepare numerical mesh instances at each camera's exposure time."""
        self._assert_owner()
        if self.source_error:
            raise RuntimeError(self.source_error)
        if self._history and self._manager.get_simulation_time() < self._history[-1][0]:
            self.reset_history()
        if not self._history:
            raise RuntimeError('Robot pose history is empty; wait for fresh physics')
        snapshots: dict[str, RobotSnapshot] = {}
        instances: dict[float, tuple[MeshInstance, ...]] = {}
        for frame in frames:
            timestamp, matrices = min(self._history, key=lambda item: abs(item[0] - frame.token[1]))
            if abs(timestamp - frame.token[1]) > self.pose_tolerance:
                raise RuntimeError(f'No robot pose at camera exposure: {frame.camera_id}, {frame.token[1]}')
            if timestamp not in instances:
                instances[timestamp] = tuple(MeshInstance(part.mesh,
                    matrices[self._body_indices[part.rigid_path]] @ part.local_to_rigid) for part in self._parts)
            snapshots[frame.camera_id] = RobotSnapshot(instances[timestamp], timestamp, frame.token)
        return snapshots

    def close(self) -> None:
        """Deregister the owned post-physics callback and discard pose history."""
        if self._closed:
            return
        self._assert_owner()
        self._closed = True
        self._manager.deregister_callback(self._callback_id)
        self._history.clear()
