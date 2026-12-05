"""One-file setup parsing and preservation of the playground's effective values."""
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

import numpy as np

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.world.perception import PerceptionConfig, MultiViewConfig, build_perception_provider

PLAYGROUND = Path(__file__).resolve().parents[2]/'config/scenes/playground.toml'


class SetupConfigTests(unittest.TestCase):
    def test_scene_tomls_use_canonical_perception_configuration(self):
        self.assertEqual(PerceptionConfig.__module__, 'robot_skill_stack.world.perception.config')
        self.assertEqual(MultiViewConfig.__module__, 'robot_skill_stack.world.perception.config')
        for path in sorted(PLAYGROUND.parent.glob('*.toml')):
            with self.subTest(path=path):
                cfg = load_scene_config(path)
                self.assertIs(type(cfg.perception), PerceptionConfig)
                self.assertIs(type(cfg.multi_view), MultiViewConfig)

    def load(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'setup.toml'
            path.write_text(text)
            return load_scene_config(path)

    def test_rgbd_does_not_require_ground_truth_configuration(self):
        text = PLAYGROUND.read_text().split('# Optional oracle')[0]
        cfg = self.load(text)
        self.assertEqual(cfg.ground_truth.objects, {})
        self.assertIsNone(cfg.ground_truth.objects_root)

    def test_ground_truth_does_not_require_camera_configuration(self):
        text = PLAYGROUND.read_text().replace('provider = "perception"', 'provider = "ground_truth"')
        text = text.replace('source = "rgbd"', 'source = "ground_truth"')
        text = text.replace('[perception]\ncamera_prim_path = "/World/PerceptionCamera"', '')
        cfg = self.load(text)
        self.assertIsNone(cfg.perception.camera_prim_path)
        self.assertEqual(cfg.ground_truth.objects['cube'].prim_path, '/World/Objects/Cube')

    def test_scene_properties_reach_perception_independently_of_algorithm_defaults(self):
        text = PLAYGROUND.read_text().replace('support_plane_z = 0.0', 'support_plane_z = 0.35')
        text = text.replace('[0.20, -0.40, 0.0]', '[0.20, -0.40, 0.35]')
        text = text.replace('[0.70, 0.40, 0.22]', '[0.70, 0.40, 0.57]')
        cfg = self.load(text)
        source = build_perception_provider('perception', NS(get_intrinsics=lambda: np.eye(3)), scene=cfg.scene)
        self.assertEqual(source.discoverer.support_plane_z, .35)
        np.testing.assert_array_equal(source.discoverer.workspace_min, [.2, -.4, .35])
        self.assertEqual(source.discoverer.min_component_pixels, 30)

    def test_bad_scene_geometry_resolution_and_missing_references_are_rejected(self):
        text = PLAYGROUND.read_text()
        for before, after in (
            ('[0.20, -0.40, 0.0]', '[0.2, 0.3]'),
            ('[0.70, 0.40, 0.22]', '[0.1, 0.4, 0.22]'),
            ('support_plane_z = 0.0', 'support_plane_z = nan'),
            ('[perception]', '[perception]\nresolution=[640,0]'),
            ('camera_prim_path = "/World/PerceptionCamera"', ''),
            ('prim_path = "/Franka"', 'prim_path="relative"'),
        ):
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.load(text.replace(before, after))
        with self.assertRaises(ValueError):
            self.load(text.replace('provider = "perception"', 'provider = "ground_truth"').split('# Optional oracle')[0])
