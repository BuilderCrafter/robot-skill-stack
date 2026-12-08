"""Desktop previews of published occupancy, extracted cuboids, actual Place decisions and planned tool paths."""

from itertools import product
import logging

import numpy as np

from robot_skill_stack.common.rotations import quat_matrix
from robot_skill_stack.world.spatial_mapping.occupancy import OccupancyState

MAX_DISPLAY_CELLS = 8192
CORNERS = np.array(list(product((0.0, 1.0), repeat=3)))
EDGES = np.array([(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if not i & bit])


class PlacementPreview:
    """Observe the ordinary planner's single return value, before motion begins."""

    def __init__(self, planner, on_result):
        self.planner, self.on_result = planner, on_result

    def evaluate(self, obj, target):
        result = self.planner.evaluate(obj, target)
        try:
            self.on_result(target, result)
        except Exception:
            logging.getLogger(__name__).exception('Could not display placement decision')
        return result


def placement_marker(generation, target, result):
    details = result.details
    if (
        details.get('generation', generation) != generation
        or target.frame != 'world'
        or not np.isfinite(target.position).all()
    ):
        return None
    return dict(
        generation=generation,
        revision=details.get('revision'),
        timestamp=details.get('timestamp'),
        center=tuple(target.position),
        reason=None if result.ok else result.failure_reason.value,
        lower=tuple(details['lower_m']) if 'lower_m' in details else None,
        upper=tuple(details['upper_m']) if 'upper_m' in details else None,
    )


def mapping_packet(generation, view, valid_until, options, marker, bounds=None, path=None):
    """Prepare a complete replacement on the bounded sender, using only enabled products."""
    packet = dict(
        generation=generation,
        revision=None,
        timestamp=None,
        valid_until=valid_until,
        bounds=bounds,
        cells=None,
        boxes=None,
        boxes_until=valid_until,
        placement=marker,
        path=path,
    )
    if view is None:
        return packet
    packet.update(revision=view.revision, timestamp=view.timestamp)
    if options.occupied_voxels:
        grid = view.published_occupancy
        occupied = np.flatnonzero(grid.states == OccupancyState.OCCUPIED)
        deadlines = grid.last_observed.ravel()[occupied] + view.evidence_ttl
        live = deadlines > view.evaluated_at
        occupied, deadlines = occupied[live], deadlines[live]
        if len(occupied) > MAX_DISPLAY_CELLS:
            selected = np.linspace(0, len(occupied) - 1, MAX_DISPLAY_CELLS, dtype=int)
            occupied, deadlines = occupied[selected], deadlines[selected]
        indices = np.column_stack(np.unravel_index(occupied, grid.spec.shape))
        lower = grid.spec.bounds_min + indices * grid.spec.voxel_size
        upper = np.minimum(lower + grid.spec.voxel_size, grid.spec.bounds_max)
        packet['cells'] = lower, upper, deadlines
    if options.obstacle_boxes and view.obstacles is not None and view.obstacles.boxes:
        boxes = view.obstacles.boxes
        packet['boxes_until'] = min(valid_until, min(b.expires_at for b in boxes))
        packet['boxes'] = np.array(
            [b.center + ((CORNERS - 0.5) * b.dimensions) @ quat_matrix(b.orientation).T for b in boxes]
        )
    return packet


def _lines(o3d, corners, color, *, broken=False):
    """Batch cuboids into one LineSet. Gaps distinguish voxels from full obstacle edges."""
    count = len(corners)
    if broken:
        start, end = corners[:, EDGES[:, 0]], corners[:, EDGES[:, 1]]
        points = np.concatenate((corners, start + 0.25 * (end - start), end - 0.25 * (end - start)), axis=1)
        edges = np.vstack(
            (
                np.column_stack((EDGES[:, 0], np.arange(8, 20))),
                np.column_stack((EDGES[:, 1], np.arange(20, 32))),
            )
        )
    else:
        points, edges = corners, EDGES
    indices = (edges + np.arange(count)[:, None, None] * points.shape[1]).reshape(-1, 2)
    lines = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(points.reshape(-1, 3)), o3d.utility.Vector2iVector(indices)
    )
    lines.paint_uniform_color(color)
    return lines


def mapping_geometries(o3d, packet, now):
    """Return world-space geometry and the next time displayed evidence will expire."""
    geometries = []
    next_expiry = float('inf')
    cells = packet['cells']
    if cells is not None and now < packet['valid_until']:
        lower, upper, deadlines = cells
        live = deadlines > now
        if live.any():
            lower, upper = lower[live], upper[live]
            corners = lower[:, None, :] + CORNERS * (upper - lower)[:, None, :]
            geometries.append(_lines(o3d, corners, (0.18, 0.57, 0.83), broken=True))
            next_expiry = min(packet['valid_until'], deadlines[live].min())
    if packet['boxes'] is not None and now < packet['boxes_until']:
        geometries.append(_lines(o3d, packet['boxes'], (1.0, 0.73, 0.15)))
        next_expiry = min(next_expiry, packet['boxes_until'])
    marker = packet['placement']
    if marker is not None:
        accepted = marker['reason'] is None
        color = (0.15, 1.0, 0.38) if accepted else (1.0, 0.16, 0.18)
        dot = o3d.geometry.TriangleMesh.create_sphere(radius=0.012 if accepted else 0.007, resolution=8)
        dot.translate(marker['center'])
        dot.paint_uniform_color(color)
        geometries.append(dot)
        if marker['lower'] is not None and marker['upper'] is not None:
            lower, upper = np.asarray(marker['lower']), np.asarray(marker['upper'])
            geometries.append(_lines(o3d, (lower + CORNERS * (upper - lower))[None, ...], color))
    path = packet['path']
    if path is not None:
        xyz = path['xyz']
        if len(xyz) > 1:
            edges = np.column_stack((np.arange(len(xyz) - 1), np.arange(1, len(xyz))))
            line = o3d.geometry.LineSet(o3d.utility.Vector3dVector(xyz), o3d.utility.Vector2iVector(edges))
            line.paint_uniform_color((1.0, 0.12, 0.88))
            geometries.append(line)
        endpoints = [(xyz[0], (0.96, 0.96, 0.96))]
        if len(xyz) > 1:
            endpoints.append((xyz[-1], (0.10, 1.0, 1.0)))
        for position, color in endpoints:
            dot = o3d.geometry.TriangleMesh.create_sphere(radius=0.009, resolution=8)
            dot.translate(position)
            dot.paint_uniform_color(color)
            geometries.append(dot)
    return geometries, next_expiry
