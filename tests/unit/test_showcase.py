"""Showcase selection, measured data, runtime hooks and bounded desktop transport."""

from dataclasses import replace
from pathlib import Path
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.integrations.isaac.observation_runtime import ObservationRuntime
from robot_skill_stack.visualization.config import (
    CameraOptions,
    MappingOptions,
    PerceptionOptions,
    VisualizationConfig,
)
from robot_skill_stack.visualization.desktop import color_depth, main as desktop_main
from robot_skill_stack.visualization.packets import (
    CameraSample,
    camera_packet,
    candidate_color,
    scene_packet,
    wireframe,
)
from robot_skill_stack.visualization.runtime import Showcase
from robot_skill_stack.visualization.transport import ViewerProcess
from robot_skill_stack.world.common.camera import DepthFrame
from robot_skill_stack.world.model import WorldModel, WorldModelUpdater
from robot_skill_stack.world.model.primitives import PrimitiveGeometry
from robot_skill_stack.world.perception import build_perception_provider
from robot_skill_stack.world.perception.multiview.fitting import PrimitiveFit
from robot_skill_stack.world.perception.multiview.provider import MultiViewResult
from robot_skill_stack.world.perception.multiview.tracking import Detection
from tests.support.multiview_fixtures import analytic_frames
from tests.support.primitive_scene import FrameCamera, Solid, render
from tests.unit.test_observation_runtime import ControlledWorker


class ShowcaseTests(unittest.TestCase):
    def test_profiles_options_and_selection(self):
        for name in ('playground', 'multiview_playground', 'multiview_perception_final'):
            cfg = load_scene_config(f'config/scenes/{name}.toml')
            self.assertEqual(cfg.visualization.viewers(cfg.world.provider, True), ())
        for name in ('showcase_v1', 'showcase_multiview'):
            cfg = load_scene_config(f'config/scenes/{name}.toml')
            self.assertEqual(
                cfg.visualization.viewers(cfg.world.provider, True), ('camera', 'perception', 'mapping')
            )
        config = VisualizationConfig(enabled=True)
        self.assertEqual(config.viewers('ground_truth', True), ('camera', 'mapping'))
        self.assertEqual(config.viewers('ground_truth', False), ('mapping',))
        only_specific = replace(
            config,
            camera=CameraOptions(False, False, True),
            perception=PerceptionOptions(True, False, False),
            mapping=MappingOptions(False, False, False),
        )
        self.assertEqual(only_specific.viewers('ground_truth', True), ())
        self.assertEqual(only_specific.viewers('perception', True), ('camera',))
        self.assertEqual(only_specific.viewers('multi_view', True), ('perception',))
        for table in (
            {'enabled': 1},
            {'update_hz': 0},
            {'update_hz': float('nan')},
            {'camera': {'rgb': 'yes'}},
        ):
            with self.assertRaises(ValueError):
                VisualizationConfig.from_table(table)

    def test_depth_and_segmentation_keep_scale_colors_and_exposure(self):
        depth = np.array([[np.nan, np.inf, -1, 0, 0.1, 0.2, 1, 2, 4]])
        colors = color_depth(depth)
        np.testing.assert_equal(colors[0, :4], 0)
        np.testing.assert_equal(colors[:, 4], colors[:, 5])
        np.testing.assert_equal(colors[:, 7], colors[:, 8])
        np.testing.assert_equal(colors[:, 6:7], color_depth(np.array([[1.0]])))
        masks = (depth == 1, depth == 4)
        sample = CameraSample(15.0, np.full((1, 9, 4), 67, np.uint8), depth, 14.0, depth.shape, masks)
        path, stamp, mask_at, rgb, z, labels = camera_packet({'/A': sample})[0]
        self.assertEqual((path, stamp, mask_at), ('/A', 15.0, 14.0))
        self.assertEqual(rgb.shape, (1, 9, 3))
        np.testing.assert_equal(rgb, 67)
        np.testing.assert_allclose(z, depth, equal_nan=True)
        for i, mask in enumerate(masks):
            np.testing.assert_equal(labels[mask][0], np.rint(255 * np.array(candidate_color(i))))
        self.assertFalse(labels[~(masks[0] | masks[1])].any())

    def test_wireframes_use_local_fit_extents_and_world_orientations(self):
        center = np.array([4.0, 5.0, 6.0])
        box = PrimitiveGeometry('cube', box_size=[0.1, 0.2, 0.3], yaw=np.pi / 2)
        points, lines = wireframe(center, box)
        np.testing.assert_allclose(points.mean(axis=0), center)
        np.testing.assert_allclose(np.ptp(points, axis=0), [0.2, 0.1, 0.3])
        self.assertEqual(len(lines), 12)
        sphere = PrimitiveGeometry('sphere', radius=0.15)
        points, _ = wireframe(center, sphere)
        np.testing.assert_allclose(np.linalg.norm(points - center, axis=1), 0.15)
        cylinder = PrimitiveGeometry('cylinder', axis=[1.0, 2.0, 3.0], radius=0.08, length=0.22)
        points, _ = wireframe(center, cylinder)
        axial = (points - center) @ cylinder.axis
        np.testing.assert_allclose(abs(axial), 0.11)
        np.testing.assert_allclose(
            np.linalg.norm(points - center - np.outer(axial, cylinder.axis), axis=1), 0.08
        )
        self.assertIsNone(wireframe(center, PrimitiveGeometry('unknown')))
        fit = PrimitiveFit(box, center, np.array([0.2, 0.1, 0.3]))
        result = MultiViewResult(1.0, (Detection(fit, np.array([center]), ()),))
        opts = PerceptionOptions(False, False, True)
        clouds, wires = scene_packet(result, True, opts)
        self.assertFalse(clouds)
        self.assertEqual(wires[0][2], (0.66, 0.66, 0.66))
        box.metadata['parameter_observable'] = True
        self.assertEqual(scene_packet(result, True, opts)[1][0][2], candidate_color(0))

    def test_two_real_processors_feed_the_observation_runtime_taps(self):
        for name in ('showcase_v1', 'showcase_multiview'):
            cfg = load_scene_config(f'config/scenes/{name}.toml')
            v1 = cfg.world.provider == 'perception'
            if v1:
                f = render([Solid('cube')])
                source = FrameCamera(f)
                frames = [
                    DepthFrame(
                        cfg.semantic_camera_paths[0],
                        (1.0, 0.1),
                        f.depth,
                        f.intrinsics,
                        f.world_from_camera,
                        10.0,
                        f.rgb,
                    )
                ]
            else:
                source = Mock()  # Shared frames bypass rig capture.
                frames = [
                    replace(f, camera_id=p, acquired_at=10.0)
                    for f, p in zip(analytic_frames([Solid('sphere')]), cfg.semantic_camera_paths)
                ]
            provider = build_perception_provider(
                cfg.world.provider, source, scene=cfg.scene, settings=cfg.multi_view
            )
            updater = WorldModelUpdater(WorldModel(), provider)
            rt = ObservationRuntime(Mock(), cfg, updater)
            camera, scene = Mock(), Mock()
            rt.showcase = Showcase(
                cfg.visualization,
                cfg.world.provider,
                cfg.semantic_camera_paths,
                {'camera': camera, 'perception': scene},
            )
            rt.pool = Mock()
            rt.pool.batch.return_value = frames
            worker = ControlledWorker(provider.processor.compute)
            rt._semantic_worker = worker
            self.addCleanup(rt.close)
            with patch('time.monotonic', return_value=10.1):
                rt._acquire_semantic()
                rt.pool.batch.assert_called_once()
                if not v1:
                    self.assertEqual(worker.pending[0].fused_preview_period, 0.5)
                    sampled = worker.pending[0]
                worker.finish()
                result = worker.result.value
                rt._publish_semantic()
            self.assertEqual(updater.health.last_frame_at, 10.0)
            images = camera.offer.call_args.args[0]()
            clouds, wires = scene.offer.call_args.args[0]()
            self.assertEqual(len(images), len(frames))
            self.assertTrue(wires)
            if v1:
                c = result.candidates[0]
                np.testing.assert_equal(images[0][-1].any(axis=2), c.mask)
                np.testing.assert_allclose(clouds[0][0], c.metadata['points'])
            else:
                self.assertIsNone(images[0][-1])
                np.testing.assert_allclose(clouds[0][0], result.detections[0].points)
                np.testing.assert_allclose(clouds[-1][0], result.fused_cloud)
                self.assertIsNone(provider.processor.compute(replace(sampled, timestamp=10.4)).fused_cloud)
                self.assertIsNotNone(provider.processor.compute(replace(sampled, timestamp=10.5)).fused_cloud)
                self.assertIsNone(provider.processor.compute(provider.acquire(frames=frames)).fused_cloud)
            rt.close()
            scene.close.assert_called_once()
            camera.close.assert_called_once()

    def test_mapping_only_and_shared_camera_handling(self):
        camera = Mock()
        config = VisualizationConfig(enabled=True, camera=CameraOptions(False, True, False))
        frames = analytic_frames([])
        showcase = Showcase(config, 'ground_truth', (), {'camera': camera})
        showcase.frames(frames, mapping=True)
        rows = camera.offer.call_args.args[0]()
        self.assertEqual(len(rows), 2)
        self.assertTrue(
            all(rgb is None and depth is not None and mask is None for _, _, _, rgb, depth, mask in rows)
        )
        shared = Showcase(config, 'multi_view', ('0', '1'), {'camera': camera})
        camera.reset_mock()
        shared.frames(frames)
        shared.frames(frames, mapping=True)
        camera.offer.assert_called_once()

    def test_disabled_no_display_and_missing_interpreter(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch('robot_skill_stack.visualization.runtime.ViewerProcess') as launch,
        ):
            self.assertIsNone(Showcase.start(VisualizationConfig(), 'perception', ('/A',), False))
            with self.assertLogs('robot_skill_stack.visualization', level='WARNING'):
                self.assertIsNone(
                    Showcase.start(VisualizationConfig(enabled=True), 'perception', ('/A',), False)
                )
            launch.assert_not_called()
        with patch('robot_skill_stack.visualization.transport.PYTHON', '/missing/showcase/python'):
            with self.assertLogs('robot_skill_stack.visualization', level='WARNING'):
                viewer = ViewerProcess('camera', 0.5)
                viewer._thread.join(4)
            self.assertFalse(viewer.active)

    def test_missing_optional_library_exits_only_the_viewer(self):
        for name, module in (('camera', 'cv2'), ('perception', 'open3d'), ('mapping', 'open3d')):
            parent, child = socket.socketpair()
            with (
                parent,
                child,
                patch.dict(sys.modules, {module: None}),
                patch('sys.stderr', new_callable=io.StringIO) as diagnostic,
            ):
                self.assertEqual(desktop_main(name, child.detach()), 1)
                self.assertIn(module, diagnostic.getvalue())
                self.assertIn('install_showcase_viewers.sh', diagnostic.getvalue())
                self.assertEqual(parent.recv(1), b'')

    def test_stop_play_starts_a_new_viewer_session(self):
        cfg = load_scene_config('config/scenes/showcase_v1.toml')
        rt = ObservationRuntime(Mock(), cfg, Mock())
        rt.spatial_mapping = Mock()
        rt._playing = True
        old_session = rt.showcase = Mock()
        with patch.object(Showcase, 'start') as start:
            rt._transition(False)
            old_session.close.assert_called_once()
            self.assertIsNone(rt.showcase)
            rt._transition(True)
            rt._transition(True)
            start.assert_called_once()
            self.assertIs(rt.showcase, start.return_value)
            rt.close()
            start.return_value.close.assert_called_once()

    def test_slow_consumer_keeps_latest_packet_and_close_wakes_sender(self):
        # A real subprocess deliberately withholds its ACK. No GUI or SDK required.
        child_code = """
from multiprocessing.connection import Connection
import sys, time
from pathlib import Path
root=Path(sys.argv[2])
with Connection(int(sys.argv[1])) as c:
    (root/'first').write_text(str(c.recv()))
    while not (root/'release').exists(): time.sleep(.005)
    c.send_bytes(b'ok')
    (root/'last').write_text(str(c.recv()))
    time.sleep(20)
"""
        popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def launch(args, **kw):
                return popen([sys.executable, '-c', child_code, args[-1], directory], **kw)

            def wait_for(filename, value):
                until = time.monotonic() + 5.0
                while time.monotonic() < until:
                    if (root / filename).exists() and (root / filename).read_text() == str(value):
                        return
                    time.sleep(0.01)
                self.fail(f'Missing child receipt {filename}')

            with patch('robot_skill_stack.visualization.transport.subprocess.Popen', side_effect=launch):
                v = ViewerProcess('camera', 0.5)
                try:
                    v.offer(lambda: 1)
                    self.assertFalse(v.due())
                    wait_for('first', 1)
                    for i in range(2, 50):
                        v.offer(lambda i=i: i)
                    self.assertEqual(v.health['replaced'], 47)
                    (root / 'release').touch()
                    wait_for('last', 49)
                finally:
                    v.close()
                    v._thread.join(4)
                self.assertFalse(v._thread.is_alive())
                self.assertIsNotNone(v.child.returncode)
