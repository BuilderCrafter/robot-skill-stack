"""Build display-only numerical packets on the viewer's sending thread."""

from colorsys import hsv_to_rgb
from dataclasses import dataclass
from itertools import product

import numpy as np


def candidate_color(index):
    return hsv_to_rgb((0.08 + index * 0.61803398875) % 1.0, 0.78, 0.95)


@dataclass(frozen=True)
class CameraSample:
    acquired_at: float | None = None
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    mask_at: float | None = None
    mask_shape: tuple = ()
    masks: tuple | None = None


def _preview(image):
    step = max(1, (image.shape[1] + 319) // 320)
    return image[::step, ::step]


def camera_packet(samples):
    rows = []
    for path, sample in samples.items():
        rgb = None if sample.rgb is None else np.ascontiguousarray(_preview(sample.rgb)[..., :3])
        depth = (
            None if sample.depth is None else np.ascontiguousarray(_preview(sample.depth), dtype=np.float32)
        )
        if depth is not None:
            depth = depth.reshape(depth.shape[:2])
        labels = None
        if sample.masks is not None:
            height, width = sample.mask_shape
            step = max(1, (width + 319) // 320)
            labels = np.zeros(((height + step - 1) // step, (width + step - 1) // step, 3), dtype=np.uint8)
            for i, mask in enumerate(sample.masks):
                labels[mask[::step, ::step]] = np.rint(255 * np.array(candidate_color(i)))
        rows.append((path, sample.acquired_at, sample.mask_at, rgb, depth, labels))
    return rows


def wireframe(center, geometry):
    """World-space wire vertices and edges from local box sizes, radii and fitted axes."""
    if geometry is None or geometry.shape.value == 'unknown':
        return None
    shape = geometry.shape.value
    if shape == 'cube':
        signs = np.array(list(product((-1, 1), repeat=3)))
        yaw = geometry.yaw
        if geometry.box_size is None or yaw is None:
            return None
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        points = (signs * geometry.box_size / 2) @ rotation.T
        edges = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]
    else:
        if geometry.radius is None:
            return None
        n = 48
        theta = 2 * np.pi * np.arange(n) / n
        x, y = geometry.radius * np.cos(theta), geometry.radius * np.sin(theta)
        z = np.zeros(n)
        if shape == 'sphere':
            rings = [np.column_stack(coords) for coords in ((x, y, z), (x, z, y), (z, x, y))]
        elif shape == 'cylinder' and geometry.axis is not None and geometry.length is not None:
            axis = geometry.axis  # PrimitiveGeometry normalizes this world-space vector.
            u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
            u /= np.linalg.norm(u)
            ring = np.outer(x, u) + np.outer(y, np.cross(axis, u))
            half = axis * geometry.length / 2
            rings = [ring - half, ring + half]
        else:
            return None
        points = np.concatenate(rings)
        edges = [(j * n + i, j * n + (i + 1) % n) for j in range(len(rings)) for i in range(n)]
        if shape == 'cylinder':
            edges.extend((i, i + n) for i in range(0, n, n // 4))
    return np.asarray(center) + points, np.asarray(edges, dtype=np.int32)


def scene_packet(result, multiview, options):
    """Use the same candidate order as V1 masks. Fused samples have a neutral color."""
    clouds, wires = [], []
    if multiview:
        items = ((d.points, d.fit.center, d.fit.geometry) for d in result.detections)
    else:
        items = (
            (c.metadata.get('points'), c.position, c.metadata.get('geometry')) for c in result.candidates
        )
    for i, (points, center, geometry) in enumerate(items):
        color = candidate_color(i)
        if options.object_clouds and points is not None and len(points):
            clouds.append((np.asarray(points, dtype=np.float32), color))
        if options.fitted_primitives:
            wire = wireframe(center, geometry)
            if wire is not None:
                verified = not multiview or geometry.metadata.get('parameter_observable', False)
                wires.append((*wire, color if verified else (0.66, 0.66, 0.66)))
    if multiview and options.fused_cloud and result.fused_cloud is not None and len(result.fused_cloud):
        clouds.append((np.asarray(result.fused_cloud, dtype=np.float32), (0.31, 0.36, 0.40)))
    return clouds, wires
