"""Mapping viewer contracts using accepted publications and the ordinary Place planner."""

import asyncio
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.visualization.config import MappingOptions, VisualizationConfig
from robot_skill_stack.visualization.mapping import PlacementPreview, mapping_geometries, mapping_packet
from robot_skill_stack.visualization.runtime import Showcase
from robot_skill_stack.world.model import WorldObject
from robot_skill_stack.world.spatial_mapping import (
    MappingInput,
    MappingService,
    ObstacleBox,
    ObstaclePacket,
    OccupancyState,
)
from tests.unit.test_occupancy_placement import placement_fixture
from tests.unit.test_runtime_bootstrap import bootstrap_fixture
from tests.unit.test_spatial_mapping_robot_filter import frame, snapshot
from tests.unit.test_spatial_mapping_runtime import ManualWorker, gt, settings


def showcase(options=MappingOptions()):
    viewer = Mock()
    return Showcase(
        VisualizationConfig(enabled=True, mapping=options), 'ground_truth', (), {'mapping': viewer}
    ), viewer


def placement_source(**cells):
    source, planner = placement_fixture(**cells)
    spec = source.snapshot.return_value.spec
    source.settings.bounds_min, source.settings.bounds_max = spec.bounds_min, spec.bounds_max
    return source, planner


def last_packet(viewer):
    return viewer.offer.call_args.args[0]()


class MappingShowcaseTests(unittest.TestCase):
    def test_source_matrix_independent_switches_and_profiles(self):
        for provider in ('perception', 'multi_view', 'ground_truth'):
            for rgbd in (False, True):
                for options in (
                    MappingOptions(True, False, False),
                    MappingOptions(False, True, False),
                    MappingOptions(False, False, True),
                    MappingOptions(False, False, False),
                ):
                    cfg = VisualizationConfig(enabled=True, mapping=options)
                    for extracts in (False, True):
                        selected = cfg.viewers(provider, rgbd, extracts)
                        self.assertEqual(
                            'mapping' in selected,
                            options.occupied_voxels
                            or options.placement_candidates
                            or (extracts and options.obstacle_boxes),
                        )
                        self.assertEqual('perception' in selected, provider != 'ground_truth')
                        self.assertEqual('camera' in selected, rgbd or provider != 'ground_truth')
        for profile in ('showcase_v1', 'showcase_multiview', 'showcase_ground_truth'):
            cfg = load_scene_config(f'config/scenes/{profile}.toml')
            self.assertTrue(cfg.spatial_mapping.extract_obstacles)
            self.assertEqual(cfg.motion.strategy, 'direct')
            self.assertEqual(cfg.visualization.mapping, MappingOptions())
        with self.assertRaises(ValueError):
            VisualizationConfig.from_table({'mapping': {'occupied_voxels': 'yes'}})
        self.assertFalse(
            load_scene_config('config/scenes/playground.toml').spatial_mapping.extract_obstacles
        )

    def test_published_cells_clipped_bounds_oriented_box_and_empty_channels(self):
        source, _ = placement_fixture(occupied=[(25, 16, 6), (0, 0, 0)], unknown=[(8, 16, 6)])
        box = ObstacleBox(
            'tilted',
            (0.24, -0.1, 0.2),
            (0.1, 0.2, 0.3),
            3.75,
            (np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0),
        )
        view = replace(source.snapshot(), obstacles=ObstaclePacket((box,), None))
        packet = mapping_packet(0, view, 4.0, MappingOptions(), None)
        lower, upper, _ = packet['cells']
        np.testing.assert_allclose(lower, [[0.0, -0.5, -0.0625], [0.78125, 0.0, 0.125]])
        np.testing.assert_allclose(upper, [[0.03125, -0.46875, -0.03125], [0.79, 0.03125, 0.15625]])
        (corners,) = packet['boxes']
        np.testing.assert_allclose(corners.mean(0), box.center)
        # Extrusion along local Y rotates towards world +Z. This also distinguishes quaternion order.
        np.testing.assert_allclose(corners[2] - corners[0], [0.0, 0.0, 0.2], atol=1e-14)
        np.testing.assert_allclose(np.ptp(corners, axis=0), [0.1, 0.3, 0.2])
        self.assertEqual(packet['boxes_until'], 3.75)
        with patch('numpy.flatnonzero', side_effect=AssertionError('disabled voxel scan')):
            only_boxes = mapping_packet(0, view, 4.0, MappingOptions(False, True, False), None)
            self.assertIsNone(only_boxes['cells'])
        empty = placement_fixture()[0].snapshot()
        empty = mapping_packet(
            0, replace(empty, obstacles=ObstaclePacket((), None)), 4.0, MappingOptions(), None
        )
        self.assertEqual(empty['cells'][0].shape, (0, 3))
        self.assertIsNone(empty['boxes'])
        self.assertIsNone(mapping_packet(0, view, 4.0, MappingOptions(True, False, False), None)['boxes'])

    def test_only_accepted_publications_replace_visible_state(self):
        now = [100.2]
        service = MappingService(settings(), worker_factory=ManualWorker, clock=lambda: now[0])
        self.addCleanup(service.close)
        ui, viewer = showcase()
        service.submit(MappingInput(ground_truth=gt()))
        service._worker.finish()
        ui.update_mapping(service)
        self.assertIsNone(last_packet(viewer)['timestamp'])  # Worker completion still awaits admission.
        service.poll()
        ui.update_mapping(service)
        self.assertEqual(last_packet(viewer)['timestamp'], 100.0)
        self.assertEqual(len(last_packet(viewer)['cells'][0]), 1)
        now[0] = 100.4
        service.submit(MappingInput(ground_truth=replace(gt(100.3), items=())))
        service._worker.finish()
        service.poll()
        ui.update_mapping(service)
        self.assertEqual(last_packet(viewer)['revision'], 2)
        self.assertEqual(len(last_packet(viewer)['cells'][0]), 0)
        service.note_source_failure('camera failed')
        ui.update_mapping(service)
        self.assertIsNone(last_packet(viewer)['cells'])
        service.submit(MappingInput(ground_truth=gt(100.4)))
        service._worker.finish()
        service.reset()
        self.assertIsNone(service.poll())
        ui.update_mapping(service)
        self.assertEqual((last_packet(viewer)['generation'], last_packet(viewer)['timestamp']), (1, None))

    def test_filtered_rgbd_publication_uses_original_age_and_display_budget(self):
        now = [100.2]
        cfg = settings(
            source='rgbd',
            stride=1,
            automatic_robot_filter=True,
            max_frame_age=0.5,
            bounds_min=(-0.1, -0.1, 0.0),
            bounds_max=(0.1, 0.1, 1.1),
        )
        service = MappingService(cfg, worker_factory=ManualWorker, clock=lambda: now[0])
        self.addCleanup(service.close)
        image = frame([[1.0, 1.0], [1.0, 1.0]])
        service.submit(MappingInput(frames=(image,), robot_snapshots={'A': snapshot(parts=())}))
        service._worker.finish()
        self.assertTrue(service.poll().accepted)
        ui, viewer = showcase()
        with patch('robot_skill_stack.visualization.mapping.MAX_DISPLAY_CELLS', 1):
            ui.update_mapping(service)
            packet = last_packet(viewer)
        self.assertEqual(len(packet['cells'][0]), 1)
        self.assertGreater(
            (service.snapshot().published_occupancy.states == OccupancyState.OCCUPIED).sum(), 1
        )
        self.assertEqual((packet['timestamp'], packet['valid_until']), (100.0, 100.5))
        now[0] = 100.5
        self.assertTrue(service.snapshot().health['fresh'])
        ui.update_mapping(service)
        self.assertIsNone(last_packet(viewer)['timestamp'])

    def test_real_placement_results_are_unchanged_and_retained_independently(self):
        obj = WorldObject('held', size=np.full(3, 0.0625))
        source, planner = placement_source(occupied=[(8, 16, 6)])
        ui, viewer = showcase()
        watch = PlacementPreview(
            planner, lambda target, result: ui.placement(source.generation, target, result)
        )
        for target, reason in ((Pose([0.25, 0, 0.125]), 'target_occupied'), (Pose([0.5, 0, 0.125]), None)):
            baseline = planner.evaluate(obj, target)
            with patch.object(planner, 'evaluate', wraps=planner.evaluate) as evaluate:
                self.assertEqual(watch.evaluate(obj, target), baseline)
                evaluate.assert_called_once_with(obj, target)
            ui.update_mapping(source)
            marker = last_packet(viewer)['placement']
            self.assertEqual(marker['reason'], reason)
            np.testing.assert_equal(marker['center'], target.position)
            np.testing.assert_equal(marker['lower'], baseline.details['lower_m'])
            np.testing.assert_equal(marker['upper'], baseline.details['upper_m'])
        old = source.snapshot.return_value
        source.snapshot.return_value = replace(old, _snapshot=replace(old.published_occupancy, revision=2))
        ui.update_mapping(source)
        self.assertEqual(last_packet(viewer)['revision'], 2)
        self.assertEqual(last_packet(viewer)['placement'], marker)
        self.assertEqual(marker['revision'], 1)
        source.snapshot.return_value = replace(old, status='stale')
        ui.update_mapping(source)
        self.assertIsNone(last_packet(viewer)['cells'])
        self.assertEqual(last_packet(viewer)['placement'], marker)
        source.generation += 1
        ui.update_mapping(source)
        self.assertIsNone(last_packet(viewer)['placement'])

    def test_placement_only_and_renderer_expiry(self):
        source, planner = placement_source(occupied=[(8, 16, 6)])
        ui, viewer = showcase(MappingOptions(False, False, True))
        obj, target = WorldObject('held', size=np.full(3, 0.0625)), Pose([0.25, 0, 0.125])
        ui.placement(0, target, planner.evaluate(obj, target))
        source.snapshot.reset_mock()
        ui.update_mapping(source)
        source.snapshot.assert_not_called()
        marker = last_packet(viewer)['placement']
        view = replace(
            source.snapshot(),
            obstacles=ObstaclePacket((ObstacleBox('x', (0.3, 0, 0.2), (0.1,) * 3, 3.6),), None),
        )
        packet = mapping_packet(0, view, 4.0, MappingOptions(), marker)
        sdk = Mock()
        sdk.utility.Vector3dVector = sdk.utility.Vector2iVector = np.asarray
        self.assertEqual(len(mapping_geometries(sdk, packet, 3.5)[0]), 4)
        after_box, deadline = mapping_geometries(sdk, packet, 3.6)
        self.assertEqual((len(after_box), deadline), (3, 4.0))
        remaining, deadline = mapping_geometries(sdk, packet, 4.0)
        self.assertEqual((len(remaining), deadline), (2, float('inf')))
        sdk.geometry.TriangleMesh.create_sphere.assert_called_with(radius=0.007, resolution=8)
        bad_frame = replace(target, frame='tool')
        ui.placement(0, bad_frame, planner.evaluate(obj, bad_frame))
        ui.update_mapping(source)
        self.assertIsNone(last_packet(viewer)['placement'])
        with self.assertLogs('robot_skill_stack.visualization', level='ERROR'):
            failure = PlacementPreview(planner, Mock(side_effect=RuntimeError('viewer closed')))
            self.assertEqual(failure.evaluate(obj, target), planner.evaluate(obj, target))

    def test_ground_truth_profile_wires_real_planner_and_one_extractor(self):
        config = load_scene_config('config/scenes/showcase_ground_truth.toml')
        with bootstrap_fixture() as (bootstrap, _):
            ui, viewer = showcase()
            with (
                patch.object(bootstrap, 'load_scene_config', return_value=config),
                patch.object(Showcase, 'start', return_value=ui),
                patch(
                    'robot_skill_stack.integrations.isaac.observation_runtime.ProcessWorker', ManualWorker
                ),
            ):
                bundle = asyncio.run(bootstrap.build_runtime('showcase_ground_truth.toml'))
            self.addCleanup(bundle.close)
            service = bundle.spatial_mapping
            self.assertEqual(
                service._processor._obstacle_settings.max_obstacles, config.mapping_settings.max_obstacles
            )
            placement = bundle.runtime.registry.get('place').placement_planner
            target = Pose([0.4, 0.0, 0.025])
            result = placement.evaluate(WorldObject('held', size=np.full(3, 0.05)), target)
            self.assertEqual(result.failure_reason.value, 'mapping_unavailable')
            runtime = bundle.observation_runtime
            bundle.world.current_time = 1.0
            with patch(
                'robot_skill_stack.integrations.isaac.spatial_mapping.ground_truth.prepare_ground_truth',
                side_effect=lambda *a, **kw: gt(service.clock()),
            ):
                runtime._on_update()
                service._worker.finish()
                runtime._on_update()
            packet = last_packet(viewer)
            self.assertEqual(
                packet['bounds'], (config.mapping_settings.bounds_min, config.mapping_settings.bounds_max)
            )
            self.assertEqual(packet['revision'], 1)
            self.assertIsNotNone(packet['boxes'])
            self.assertEqual(packet['placement']['reason'], 'mapping_unavailable')
            bundle.close()
            viewer.close.assert_called_once()
