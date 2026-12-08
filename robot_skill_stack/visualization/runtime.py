"""Showcase taps for already-admitted camera frames and semantic results."""

from dataclasses import replace
from functools import partial, wraps
import logging
import os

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
    def start(cls, config, provider, semantic_paths, has_mapping_cameras):
        names = config.viewers(provider, has_mapping_cameras)
        if not names:
            return None
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            LOG.warning('Showcase windows unavailable: no graphical desktop display')
            return None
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

    def close(self):
        for viewer in (self.camera, self.perception):
            if viewer is not None:
                viewer.close()
        self.camera = self.perception = None
        self.images.clear()
