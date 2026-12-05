import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from robot_skill_stack.integrations.isaac.config import load_scene_config
from tests.unit.test_runtime_bootstrap import bootstrap_fixture

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT/'config/scenes/multiview_playground.toml'
CAMERA_SETTING = 'camera_prim_paths = ["/World/PerceptionCamera", "/World/PerceptionCameraSide"]'


class ConfigFactoryTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.toml'
            path.write_text(text)
            return load_scene_config(path)

    def camera_config(self, paths):
        return self.load(PROFILE.read_text().replace(
            CAMERA_SETTING, 'camera_prim_paths = '+json.dumps(paths)))

    def test_duplicate_and_invalid_camera_paths_are_rejected(self):
        for paths in (["/World/A", "/World/A"], ["relative"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                self.camera_config(paths)

    def test_missing_camera_prevents_startup(self):
        cfg = self.camera_config(["/World/A", "/World/B"])
        stage = NS(GetPrimAtPath=lambda path: NS(IsValid=lambda: path != "/World/B"))
        with bootstrap_fixture() as (bootstrap, env):
            with patch.object(bootstrap, "load_scene_config", return_value=cfg), \
                 patch.object(bootstrap.omni.usd, "get_context", return_value=NS(get_stage=lambda: stage)):
                with self.assertRaisesRegex(RuntimeError, "/World/B"):
                    asyncio.run(bootstrap.build_runtime("missing.toml"))
            self.assertIsNone(env.world)
            self.assertFalse(env.providers)

    def test_factory_forwards_every_camera_and_processing_setting(self):
        for count in (1, 3):
            paths = [f'/World/Camera_{i}' for i in range(count)]
            cfg = self.camera_config(paths)
            cfg = replace(cfg, multi_view=replace(cfg.multi_view, resolution=(320, 240),
                          max_skew=.01, voxel_size=.003, stride=3))
            with self.subTest(count=count), bootstrap_fixture():
                factory = sys.modules['robot_skill_stack.integrations.isaac.world.factory']
                self.assertEqual(cfg.semantic_camera_paths, tuple(paths))
                rig = NS(close=Mock(), capture=Mock(), status={})
                module = ModuleType('rig_double')
                module.create_cameras = Mock(return_value=rig)
                app = NS(next_update_async=AsyncMock())
                with patch.dict(sys.modules, {'robot_skill_stack.integrations.isaac.world.multiview': module}), \
                     patch.object(factory.omni.kit.app, 'get_app', return_value=app):
                    provider = asyncio.run(factory.create_source(cfg))
                    module.create_cameras.assert_called_once_with(tuple(paths), (320, 240), max_skew=.01)
                    self.assertEqual((provider.processor.voxel_size, provider.processor.stride), (.003, 3))
                    provider.close()
                rig.close.assert_called_once()

    def test_source_construction_and_failed_warmup_cleanup(self):
        cfg = load_scene_config(PROFILE)
        with bootstrap_fixture() as (bootstrap, env):
            factory = sys.modules['robot_skill_stack.integrations.isaac.world.factory']
            rig = NS(close=Mock(), capture=Mock(), status={})
            module = ModuleType('rig_double')
            module.create_cameras = Mock(return_value=rig)
            with patch.dict(sys.modules, {'robot_skill_stack.integrations.isaac.world.multiview': module}):
                provider = asyncio.run(factory.create_source(cfg))
                provider.close()
                provider.close()
                rig.close.assert_called_once()
                rig.close.reset_mock()
                app = NS(next_update_async=AsyncMock(side_effect=RuntimeError('warmup failed')))
                with patch.object(factory.omni.kit.app, 'get_app', return_value=app):
                    with self.assertRaisesRegex(RuntimeError, 'warmup failed'):
                        asyncio.run(factory.create_source(cfg))
                rig.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
