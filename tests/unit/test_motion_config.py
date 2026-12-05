"""Motion selection validates before any SDK/controller construction."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from robot_skill_stack.integrations.isaac.config import MotionConfig, load_scene_config
from robot_skill_stack.world.spatial_mapping import SpatialMappingConfig


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT/'config/scenes/playground.toml'


class MotionConfigTests(unittest.TestCase):
    def load(self, section):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scene.toml'
            path.write_text(PROFILE.read_text()+'\n'+section)
            return load_scene_config(path)

    def test_missing_motion_section_defaults_to_direct(self):
        self.assertEqual(self.load('').motion.strategy, 'direct')

    def test_global_requires_enabled_mapping_for_either_source(self):
        for source in ('ground_truth', 'rgbd'):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'enabled Spatial Mapping'):
                self.load(f'[spatial_mapping]\nsource = "{source}"\n[motion]\nstrategy = "global"')

    def test_gt_global_accepts_explicit_search_limits(self):
        config = self.load('[spatial_mapping]\nenabled = true\n[motion]\nstrategy = "global"\n'
                           'rrt_seed = 7\nrrt_max_iterations = 2000')
        self.assertEqual(config.spatial_mapping.source, 'ground_truth')
        self.assertEqual((config.motion.rrt_seed, config.motion.rrt_max_iterations), (7, 2000))

    def test_rgbd_global_requires_automatic_filter(self):
        base = self.load('')
        mapping = SpatialMappingConfig(enabled=True, source='rgbd')
        motion = MotionConfig(strategy='global')
        with self.assertRaisesRegex(ValueError, 'automatic robot self-filtering'):
            replace(base, motion=motion, spatial_mapping=mapping)
        mapping = replace(mapping, automatic_robot_filter=True)
        self.assertEqual(replace(base, motion=motion, spatial_mapping=mapping).spatial_mapping, mapping)

    def test_representation_and_budget_belong_to_mapping(self):
        for options in (dict(source='ground_truth'), dict(source='rgbd', max_obstacles=63)):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, '64-obstacle'):
                SpatialMappingConfig(obstacle_representation='reconstructed', **options)
        with self.assertRaisesRegex(ValueError, 'obstacle_representation'):
            SpatialMappingConfig(obstacle_representation='unknown')
        for budget in (1, 128):
            self.assertEqual(SpatialMappingConfig(max_obstacles=budget).max_obstacles, budget)

    def test_global_search_settings_reject_invalid_programmatic_values(self):
        for value in (0, -1, 2**31, True, 1.5, None, '4'):
            with self.subTest(seed=value), self.assertRaisesRegex(ValueError, 'rrt_seed'):
                MotionConfig(strategy='global', rrt_seed=value)
        for value in (0, -1, 50001, True, 1.5, None, '100'):
            with self.subTest(iterations=value), self.assertRaisesRegex(ValueError, 'rrt_max_iterations'):
                MotionConfig(strategy='global', rrt_max_iterations=value)


if __name__ == '__main__':unittest.main()
