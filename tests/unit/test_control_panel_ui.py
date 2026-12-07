from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.runtime.skill import SkillResult, SkillStatus
from robot_skill_stack.world.model.entities import WorldObject
from robot_skill_stack.world.model.primitives import PrimitiveGeometry, PrimitiveShape
from robot_skill_stack.world.model.world_model import WorldModel
from tests.support.fake_omni_ui import extension_environment


def object_(object_id='object_1'):
    geometry = PrimitiveGeometry(shape=PrimitiveShape.CUBE, confidence=.9, box_size=[.05]*3, yaw=.4)
    return WorldObject(object_id, "cube", Pose([.45, 0, .025]), [.05]*3, geometry=geometry,
                       visible=True, source='rgbd_geometry_perception', confidence=.95)


def bundle_():
    wm = WorldModel()
    wm.register(object_())
    backend = Mock(spec=['is_ready', 'get_end_effector_pose'])
    backend.is_ready = True
    backend.get_end_effector_pose.return_value = Pose([.431, .128, .392], [0, 0, 1, 0])
    runtime = Mock()
    runtime.busy = False
    runtime.execute_async = AsyncMock(return_value=SkillResult(SkillStatus.SUCCESS, 'Done'))
    updater = Mock()
    world = Mock()
    return SimpleNamespace(world_model=wm, backend=backend, runtime=runtime, world=world,
                           world_updater=updater, close=Mock(side_effect=lambda: updater.stop(world)),
                           config=SimpleNamespace(world=SimpleNamespace(provider='perception')))


class ControlPanelTests(unittest.TestCase):
    def setUp(self):
        _, self.c, self.module = self.enterContext(extension_environment())
        self.panel = self.c.panel

    def bind(self):
        self.c.bundle = bundle_()
        self.c.selected_id = None
        self.c._refresh(force=True)
        return self.c.bundle

    def test_external_runtime_command_blocks_gui_actions(self):
        bundle = self.bind()
        bundle.runtime.busy = True
        self.c._refresh(force=True)
        self.assertFalse(self.panel.buttons['home'].enabled)
        self.c._home_clicked()
        bundle.runtime.execute_async.assert_not_awaited()

    def test_initialize_binds_runtime(self):
        bundle = bundle_()
        async def run():
            with patch.object(self.module, 'build_runtime', AsyncMock(return_value=bundle)) as build:
                self.c._initialize_clicked()
                self.assertTrue(self.c.busy)
                await asyncio.gather(*self.c._tasks)
                build.assert_awaited_once()
            self.assertIs(self.c.bundle, bundle)
            self.assertFalse(self.c.busy)
        asyncio.run(run())

    def test_runtime_shutdown_clears_session_and_reenables_profile(self):
        bundle = self.bind()
        self.c._active_profile = 'old.toml'
        self.c._diagnostic_at = 99.
        self.panel._show_details(bundle.world_model.require('object_1'))
        self.assertTrue(self.panel.buttons['shutdown'].enabled)
        self.assertFalse(self.panel.buttons['initialize'].enabled)
        self.assertFalse(self.panel.profile.enabled)
        self.c._shutdown_clicked()
        self.c._shutdown_clicked()
        bundle.close.assert_called_once()
        self.assertIsNone(self.c.bundle)
        self.assertIsNone(self.c.selected_id)
        self.assertIsNone(self.c._active_profile)
        self.assertEqual(self.c._diagnostic_at, 0.)
        self.assertEqual(self.panel.objects, ())
        self.assertIsNone(self.panel.detail_dialog)
        self.assertEqual(self.panel.runtime_info.text, 'Not initialized')
        self.assertEqual(self.panel.runtime_info.tooltip, '')
        self.assertTrue(self.panel.profile.enabled)
        self.assertTrue(self.panel.buttons['initialize'].enabled)
        for key in ('shutdown', 'pick', 'place', 'move', 'move_to', 'home', 'task', 'recovery'):
            self.assertFalse(self.panel.buttons[key].enabled, key)

    def test_shutdown_guards_initialization_skills_confirmations_and_held_state(self):
        bundle = self.bind()
        for owner in (self.c, bundle.runtime):
            owner.busy = True
            self.c._update_controls()
            self.assertFalse(self.panel.buttons['shutdown'].enabled)
            self.c._shutdown_clicked()
            owner.busy = False
        bundle.world_model.set_held('object_1', object_offset_in_ee=[0, 0, 0], uncertain=True)
        self.c._clear_held_clicked()
        self.c._shutdown_clicked()
        self.assertIsNotNone(self.c._pending_clear)
        self.c._cancel_clear_held()
        bundle.backend.is_ready = False
        self.c._refresh()
        self.assertFalse(self.panel.buttons['initialize'].enabled)
        self.assertFalse(self.panel.buttons['shutdown'].enabled)
        self.c._initialize_clicked()
        self.c._shutdown_clicked()
        bundle.close.assert_not_called()
        self.assertEqual(bundle.world_model.held_object_id, 'object_1')

    def test_close_failure_is_visible_and_failed_init_can_be_retried(self):
        bundle = self.bind()
        bundle.close.side_effect = RuntimeError('camera detach failed')
        self.c._shutdown_clicked()
        self.assertIn('camera detach failed', self.panel.status.text)
        self.assertIsNone(self.c.bundle)
        replacement = bundle_()
        self.panel.profile.model.set_value('/tmp/replacement.toml')
        async def run():
            build = AsyncMock(side_effect=[ValueError('bad profile'), replacement])
            with patch.object(self.module, 'build_runtime', build):
                self.c._initialize_clicked()
                self.c._shutdown_clicked()
                await asyncio.gather(*self.c._tasks)
                self.assertIn('bad profile', self.panel.status.text)
                self.assertTrue(self.panel.buttons['initialize'].enabled)
                self.c._initialize_clicked()
                await asyncio.gather(*self.c._tasks)
            self.assertEqual(self.c._active_profile, '/tmp/replacement.toml')
            self.assertIs(self.c.bundle, replacement)
        asyncio.run(run())

    def test_async_skill_path_and_double_click_guard(self):
        bundle = self.bind()
        async def run():
            self.c._home_clicked(); self.c._home_clicked()
            self.assertEqual(len(self.c._tasks), 1)
            await asyncio.gather(*self.c._tasks)
        asyncio.run(run())
        bundle.runtime.execute_async.assert_awaited_once_with('home')
        bundle.runtime.execute.assert_not_called()
        bundle.world.step.assert_not_called()
        self.assertFalse(self.c.busy)

    def test_all_motion_buttons_dispatch_async_with_expected_arguments(self):
        bundle = self.bind()
        bundle.world_model.register(object_('object_2'))
        self.c._select_object('object_2')
        async def run():
            for callback in (self.c._pick_clicked, self.c._place_clicked, self.c._move_clicked, self.c._home_clicked):
                callback()
                await asyncio.gather(*self.c._tasks)
        asyncio.run(run())
        names = [call.args[0] for call in bundle.runtime.execute_async.await_args_list]
        self.assertEqual(names, ['pick', 'place', 'move_to_pose', 'home'])
        self.assertEqual(bundle.runtime.execute_async.await_args_list[0].kwargs, {'object_id': 'object_2'})
        np.testing.assert_allclose(bundle.runtime.execute_async.await_args_list[1].kwargs['target'].position, [.45,.25,.025])
        bundle.runtime.execute.assert_not_called()

    def test_shutdown_closes_window_and_cancels_pending_motion(self):
        bundle = self.bind()
        async def forever(*args, **kwargs):
            await asyncio.Event().wait()
        bundle.runtime.execute_async.side_effect = forever
        window = self.c.window
        async def run():
            self.c._home_clicked()
            tasks = tuple(self.c._tasks)
            await asyncio.sleep(0)
            self.c.on_shutdown()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.assertTrue(all(task.cancelled() for task in tasks))
        asyncio.run(run())
        self.assertTrue(window.destroyed)
        self.assertIsNone(self.c._update_sub)
        bundle.world_updater.stop.assert_called_once_with(bundle.world)


if __name__ == '__main__':
    unittest.main(verbosity=2)
