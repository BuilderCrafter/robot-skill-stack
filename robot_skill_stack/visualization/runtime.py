"""Showcase taps for camera exposures, published world data and motion previews."""

from dataclasses import replace
from functools import partial, wraps
import logging
import os

import numpy as np

from .mapping import mapping_packet, placement_marker
from .packets import CameraSample, camera_packet, scene_packet
from .transport import ViewerProcess

LOG = logging.getLogger(__name__)


def _viewer_only(method):
    """Keep optional display failures outside the observation failure barriers."""

    @wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception:
            LOG.exception('Disabling showcase windows for this session')
            self.close()

    return run


class Showcase:
    @classmethod
    def start(
        cls, config, provider, semantic_paths, has_mapping_cameras, extracts_boxes=False, global_motion=False
    ):
        names = config.viewers(provider, has_mapping_cameras, extracts_boxes, global_motion)
        if not names:
            return None
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            LOG.warning('Showcase windows unavailable: no graphical desktop display')
            return None
        if not extracts_boxes:
            config = replace(config, mapping=replace(config.mapping, obstacle_boxes=False))
        if not global_motion:
            config = replace(config, motion=replace(config.motion, planned_path=False))
        viewers = {}
        for name in names:
            try:
                viewers[name] = ViewerProcess(name, 1 / config.update_hz)
            except (OSError, RuntimeError) as exc:
                LOG.warning('Cannot start %s viewer (%s). Run scripts/install_showcase_viewers.sh', name, exc)
        return cls(config, provider, semantic_paths, viewers) if viewers else None

    def __init__(self, config, provider, semantic_paths, viewers):
        self.config = config
        self.multiview = provider == 'multi_view'
        self.semantic_paths = semantic_paths
        self.mask_path = (
            semantic_paths[0] if provider == 'perception' and config.camera.segmentation else None
        )
        self.camera = viewers.get('camera')
        self.perception = viewers.get('perception')
        self.mapping = viewers.get('mapping')
        self.marker = None
        self._path_request = 0
        self.path = self._last_mapping_key = None
        self.images = {}

    @_viewer_only
    def fused_preview_period(self):
        if (
            self.multiview
            and self.config.perception.fused_cloud
            and self.perception is not None
            and self.perception.active
        ):
            return 1 / self.config.update_hz
        return None

    @_viewer_only
    def frames(self, frames, *, mapping=False):
        camera = self.camera
        options = self.config.camera
        if camera is None or not camera.active or not (options.rgb or options.depth):
            return
        changed = False
        for frame in frames:
            if mapping and frame.camera_id in self.semantic_paths:
                continue
            rgb = frame.rgb if options.rgb else None
            depth = frame.depth if options.depth else None
            previous = self.images.get(frame.camera_id, CameraSample())
            self.images[frame.camera_id] = replace(
                previous, acquired_at=frame.acquired_at, rgb=rgb, depth=depth
            )
            changed = True
        if changed and camera.due():
            camera.offer(partial(camera_packet, self.images.copy()))

    @_viewer_only
    def result(self, result):
        camera = self.camera
        if self.mask_path and camera is not None and camera.active:
            frame = result.frame
            previous = self.images.get(self.mask_path, CameraSample())
            self.images[self.mask_path] = replace(
                previous,
                mask_at=result.timestamp,
                mask_shape=frame.depth.shape,
                masks=tuple(c.mask for c in result.candidates),
            )
            if camera.due():
                camera.offer(partial(camera_packet, self.images.copy()))
        scene = self.perception
        if scene is not None and scene.due():
            if self.multiview and self.config.perception.fused_cloud and result.fused_cloud is None:
                return
            scene.offer(partial(scene_packet, result, self.multiview, self.config.perception))

    @_viewer_only
    def placement(self, generation, target, result):
        if self.config.mapping.placement_candidates and self.mapping is not None and self.mapping.active:
            self.marker = placement_marker(generation, target, result)

    @_viewer_only
    def begin_path(self, source):
        """Clear the last request and bind publication to this session and mapping generation."""
        if not self.config.motion.planned_path or self.mapping is None or not self.mapping.active:
            return None
        self._path_request += 1
        request, generation = self._path_request, source.generation
        if self.path is not None:
            self.path = None
            # Kit can be busy in synchronous RRT. Queue the clear before starting it.
            self.update_mapping(source, clear_path=True)

        def publish(view, sample_positions):
            if (
                request != self._path_request
                or source.generation != generation
                or view.generation != generation
                or self.mapping is None
                or not self.mapping.active
            ):
                return
            xyz = np.asarray(sample_positions(), dtype=float)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError('Planned path preview requires finite world XYZ positions')
            self.path = dict(
                xyz=xyz,
                source=source.settings.source,
                generation=generation,
                revision=view.revision,
                timestamp=view.timestamp,
            )
            self.update_mapping(source)

        return publish

    @_viewer_only
    def update_mapping(self, source, *, clear_path=False):
        """Read the service after publication. Marker-only and path-only sessions need no snapshot."""
        viewer = self.mapping
        if viewer is None or not (viewer.active if clear_path else viewer.due(reserve=True)):
            return
        generation = source.generation
        if self.marker is not None and self.marker['generation'] != generation:
            self.marker = None
        if self.path is not None and self.path['generation'] != generation:
            self.path = None
        options = self.config.mapping
        view, valid_until = None, 0.0
        if options.occupied_voxels or options.obstacle_boxes:
            current = source.snapshot()
            if current.generation == generation and current.health['fresh']:
                limit = current.stale_after
                if source.settings.source == 'rgbd':
                    limit = min(limit, source.settings.max_frame_age)
                valid_until = current.timestamp + limit
                if current.evaluated_at < valid_until:
                    view = current
        key = (
            generation,
            None if view is None else (view.revision, view.timestamp),
            self.marker,
            self._path_request if self.path is not None else None,
        )
        if key != self._last_mapping_key:
            self._last_mapping_key = key
            bounds = (source.settings.bounds_min, source.settings.bounds_max)
            viewer.offer(
                partial(
                    mapping_packet, generation, view, valid_until, options, self.marker, bounds, self.path
                )
            )

    def close(self):
        for viewer in (self.camera, self.perception, self.mapping):
            if viewer is not None:
                viewer.close()
        self.camera = self.perception = self.mapping = None
        self.marker = self.path = self._last_mapping_key = None
        self.images.clear()
