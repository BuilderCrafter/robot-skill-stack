"""Global path selection, frozen provenance and display lifetime without desktop or Isaac imports."""

import asyncio
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.visualization.config import MappingOptions, MotionOptions, VisualizationConfig
from robot_skill_stack.visualization.mapping import mapping_geometries
from robot_skill_stack.visualization.runtime import Showcase
from tests.unit.test_runtime_bootstrap import bootstrap_fixture
from tests.unit.test_showcase_mapping import last_packet, placement_source
from tests.unit.test_spatial_mapping_runtime import ManualWorker


class MotionShowcaseTests(unittest.TestCase):
    def test_only_requested_global_motion_opens_path_only_viewer(self):
        config = VisualizationConfig(
            enabled=True, mapping=MappingOptions(False, False, False), motion=MotionOptions(True)
        )
        for enabled in (False, True):
            for requested in (False, True):
                for global_motion in (False, True):
                    cfg = replace(config, enabled=enabled, motion=MotionOptions(requested))
                    expected = ('mapping',) if enabled and requested and global_motion else ()
                    self.assertEqual(cfg.viewers('ground_truth', False, False, global_motion), expected)
        for profile in ('playground', 'showcase_multiview', 'showcase_v1', 'showcase_ground_truth'):
            self.assertFalse(
                load_scene_config(f'config/scenes/{profile}.toml').visualization.motion.planned_path
            )
        with self.assertRaises(ValueError):
            VisualizationConfig.from_table({'motion': {'planned_path': 1}})

    def test_global_profile_wires_current_session_and_service(self):
        cfg = load_scene_config('config/scenes/showcase_global.toml')
        opts = cfg.visualization
        self.assertEqual(cfg.motion.strategy, 'global')
        self.assertEqual(cfg.mapping_settings.source, 'ground_truth')
        self.assertEqual(opts.viewers(cfg.world.provider, False, True, True), ('mapping',))
        with bootstrap_fixture() as (bootstrap, env):
            create_backend = bootstrap.create_backend

            def build(*args, **kwargs):
                backend, gripper = create_backend(*args, **kwargs)
                backend.motion_strategy = env.backend_calls[-1]['strategy_factory'](backend)
                return backend, gripper

            ui = Mock()
            with (
                patch.object(bootstrap, 'load_scene_config', return_value=cfg),
                patch.object(bootstrap, 'create_backend', side_effect=build),
                patch.object(Showcase, 'start', return_value=ui) as start,
                patch('robot_skill_stack.integrations.isaac.observation_runtime.ProcessWorker', ManualWorker),
            ):
                bundle = asyncio.run(bootstrap.build_runtime('showcase_global.toml'))
            self.addCleanup(bundle.close)
            self.assertTrue(start.call_args.kwargs['global_motion'])
            self.assertIs(bundle.backend.motion_strategy.begin_path_preview(), ui.begin_path.return_value)
            ui.begin_path.assert_called_once_with(bundle.spatial_mapping)
            bundle.observation_runtime.showcase = None
            self.assertIsNone(bundle.backend.motion_strategy.begin_path_preview())

    def test_planned_path_survives_map_expiry_and_marker_replacement_until_new_request_or_reset(self):
        source, _ = placement_source(occupied=[(1, 2, 3)])
        frozen = source.snapshot()
        viewer = Mock(active=True)
        ui = Showcase(
            VisualizationConfig(enabled=True, motion=MotionOptions(True)),
            'ground_truth',
            (),
            {'mapping': viewer},
        )
        xyz = np.array([[0.25, 0.0, 0.125], [0.3, 0.04, 0.2], [0.4, 0.1, 0.2]])
        publish = ui.begin_path(source)
        publish(frozen, lambda: xyz)
        path = last_packet(viewer)['path']
        np.testing.assert_array_equal(path['xyz'], xyz)
        self.assertEqual(
            (path['source'], path['generation'], path['revision'], path['timestamp']),
            ('ground_truth', source.generation, frozen.revision, frozen.timestamp),
        )

        newer = replace(frozen.published_occupancy, revision=frozen.revision + 1, timestamp=3.5)
        source.snapshot.return_value = replace(frozen, _snapshot=newer, evaluated_at=3.6)
        ui.update_mapping(source)
        packet = last_packet(viewer)
        self.assertEqual(packet['revision'], newer.revision)
        self.assertEqual(packet['path']['revision'], frozen.revision)
        self.assertIsNotNone(packet['cells'])

        source.snapshot.return_value = replace(source.snapshot(), evaluated_at=100.0)
        ui.marker = dict(
            generation=source.generation, center=(0.4, 0.1, 0.2), lower=None, upper=None, reason=None
        )
        ui.update_mapping(source)
        packet = last_packet(viewer)
        self.assertIsNone(packet['cells'])
        self.assertIs(packet['path'], path)
        self.assertIs(packet['placement'], ui.marker)
        sdk = Mock()
        sdk.utility.Vector3dVector = sdk.utility.Vector2iVector = np.asarray
        self.assertEqual(len(mapping_geometries(sdk, packet, 100.0)[0]), 4)
        line_points, edges = sdk.geometry.LineSet.call_args.args
        np.testing.assert_array_equal(line_points, xyz)
        np.testing.assert_array_equal(edges, [[0, 1], [1, 2]])

        viewer.due.return_value = False
        next_publish = ui.begin_path(source)
        self.assertIsNone(last_packet(viewer)['path'])  # A rejected request leaves the previous line cleared.
        unused = Mock()
        publish(frozen, unused)
        unused.assert_not_called()
        next_publish(frozen, lambda: xyz[:1])
        viewer.due.return_value = True
        ui.update_mapping(source)
        self.assertEqual(len(mapping_geometries(sdk, last_packet(viewer), 100.0)[0]), 2)
        source.generation += 1
        ui.update_mapping(source)
        self.assertIsNone(last_packet(viewer)['path'])
        self.assertIsNone(last_packet(viewer)['placement'])
        next_publish(frozen, unused)
        unused.assert_not_called()
        publish = ui.begin_path(source)
        ui.close()
        publish(Mock(generation=source.generation), unused)
        unused.assert_not_called()
        viewer.close.assert_called_once()

    def test_viewer_dismissed_before_validation_skips_fk(self):
        source, _ = placement_source()
        viewer = Mock(active=True)
        ui = Showcase(
            VisualizationConfig(enabled=True, motion=MotionOptions(True)),
            'ground_truth',
            (),
            {'mapping': viewer},
        )
        publish = ui.begin_path(source)
        viewer.active = False
        sample = Mock()
        publish(source.snapshot(), sample)
        sample.assert_not_called()
        self.assertIsNone(ui.begin_path(source))
