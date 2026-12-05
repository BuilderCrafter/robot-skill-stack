"""Cooked PhysX hull topology and body references for the independent evaluator."""
from dataclasses import dataclass

import numpy as np

from robot_skill_stack.world.spatial_mapping.robot_filter import TriangleMesh


def convex_polygon_triangles(vertices,counts,indices):
    """Fan triangulate SDK-guaranteed ordered convex faces without recooking.

    PhysX cooked float32 face vertices can have tiny nonplanarity after storage.
    Their SDK polygon topology is authoritative; the stricter authored-USD mesh
    validator is intentionally not applied to these copied SDK faces.
    """
    vertices,counts,indices = np.asarray(vertices,float),np.asarray(counts),np.asarray(indices)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or counts.ndim != 1 or counts.dtype.kind not in 'iu' or np.any(counts<3)
            or indices.ndim != 1 or indices.dtype.kind not in 'iu'
            or int(counts.sum()) != len(indices) or np.any(indices<0) or np.any(indices>=len(vertices))):
        raise ValueError('Invalid copied PhysX convex polygon topology')
    triangles,cursor = [],0
    for count in counts:
        face = indices[cursor:cursor+int(count)]
        triangles.extend((int(face[0]),int(face[i]),int(face[i+1])) for i in range(1,int(count)-1))
        cursor += int(count)
    return np.asarray(triangles,dtype=np.int64).reshape(-1,3)


@dataclass(frozen=True)
class CollisionMeshReference:
    path: str
    body_path: str
    mesh: TriangleMesh
    body_from_mesh: np.ndarray
    approximation: str = 'none'
