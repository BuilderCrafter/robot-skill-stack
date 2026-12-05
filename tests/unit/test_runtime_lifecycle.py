"""Contract regressions for native 5.1 callback retention and async UI teardown."""
import time
import asyncio
import builtins
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.integrations.isaac.observation_runtime import ObservationRuntime
from robot_skill_stack.integrations.isaac.runtime_lifecycle import PhysicsCallbackScope, construct_world_deferred
from robot_skill_stack.world.model.provider import ObservationBatch
from robot_skill_stack.world.model.updater import WorldModelUpdater
from robot_skill_stack.world.model.world_model import WorldModel
from tests.support.fake_omni_ui import extension_environment
from tests.unit.test_control_panel_ui import bundle_


class StopPlayWorld:
    """Exact relevant SDK behavior: Stop drops subscriptions, not saved callables."""
    def __init__(self):
        self._physics_functions, self._physics_callback_functions = {}, {}
        self.errors = []
    def physics_callback_exists(self, name):
        return name in self._physics_callback_functions
    def add_physics_callback(self, name, callback_fn):
        if self.physics_callback_exists(name):
            self.errors.append('already exists')
            return
        self._physics_functions[name] = self._physics_callback_functions[name] = callback_fn
    def remove_physics_callback(self, name):
        if not self.physics_callback_exists(name):
            self.errors.append("doesn't exist")
            return
        del self._physics_functions[name]
        del self._physics_callback_functions[name]
    def stop(self):
        self._physics_callback_functions.clear()
    def play(self):
        self._physics_callback_functions.update(self._physics_functions)
    def tick(self, dt=.2):
        for fn in list(self._physics_callback_functions.values()): fn(dt)


def provider():
    return SimpleNamespace(observe=Mock(side_effect=lambda context: ObservationBatch([], time.monotonic())), forget=Mock(), close=Mock())


class CallbackLifecycleTests(unittest.TestCase):
    def runtime(self, world, hz=None):
        config = load_scene_config('config/scenes/playground.toml')
        config = replace(config, world=replace(config.world, provider='ground_truth', update_hz=hz))
        updater = WorldModelUpdater(WorldModel(), provider())
        runtime = ObservationRuntime(world, config, updater)
        self.addCleanup(runtime.close)
        return runtime

    def test_ground_truth_cadence_uses_physics_time(self):
        for hz, expected in ((None, 120), (5, 10), (10, 20)):
            with self.subTest(hz=hz):
                world = StopPlayWorld()
                runtime = self.runtime(world, hz)
                asyncio.run(runtime.start(None))
                for _ in range(120):
                    world.tick(1/60)
                self.assertEqual(runtime.updater.update_count, 1 + expected)  # Includes startup.

    def test_skipped_step_still_expires_observations(self):
        world = StopPlayWorld()
        runtime = self.runtime(world, hz=1)
        asyncio.run(runtime.start(None))
        with patch.object(runtime.updater, 'cleanup', wraps=runtime.updater.cleanup) as cleanup:
            world.tick(.1)
            cleanup.assert_called_once()
        self.assertEqual(runtime.updater.update_count, 1)

    def test_reinit_after_stop_preserves_foreign_callback_and_retires_old_provider(self):
        world, foreign = StopPlayWorld(), Mock()
        world.add_physics_callback('other_extension', foreign)
        for _ in range(20):
            runtime = self.runtime(world)
            asyncio.run(runtime.start(None))
            with self.assertRaisesRegex(RuntimeError, 'started'):
                asyncio.run(runtime.start(None))
            callback = world._physics_functions['world_model_updater']
            world.tick()
            self.assertEqual(runtime.updater.update_count, 2)
            world.stop()
            runtime.close()
            runtime.close()
            callback(.2)
            world.play()
            self.assertEqual(set(world._physics_callback_functions), {'other_extension'})
            self.assertEqual(runtime.updater.provider.observe.call_count, 2)
            runtime.updater.provider.close.assert_called_once()
        self.assertEqual(foreign.call_count, 20)
        self.assertEqual(world.errors, [])

    def test_scope_rejects_unknown_retained_owner(self):
        world, foreign = StopPlayWorld(), Mock()
        world.add_physics_callback('world_model_updater', foreign)
        world.stop()
        runtime = self.runtime(world)
        with self.assertRaisesRegex(RuntimeError, 'another runtime'):
            asyncio.run(runtime.start(None))
        runtime.close()
        self.assertIs(world._physics_functions['world_model_updater'], foreign)

    def test_scope_does_not_remove_replaced_callable(self):
        world = StopPlayWorld()
        scope = PhysicsCallbackScope(world)
        scope.add_physics_callback('a', Mock())
        world._physics_functions['a'] = Mock()
        with self.assertRaisesRegex(RuntimeError, 'foreign'):
            scope.remove_physics_callback('a')

    def test_callback_exception_reported_then_can_recover(self):
        world = StopPlayWorld()
        runtime = self.runtime(world)
        asyncio.run(runtime.start(None))
        with patch.object(runtime.updater, 'update', side_effect=ValueError('bad frame')):
            world.tick()
        self.assertEqual(runtime.updater.last_error, 'ValueError: bad frame')
        world.tick()
        self.assertIsNone(runtime.updater.last_error)
        self.assertEqual(runtime.updater.update_count, 2)

    def test_registration_failure_erases_partial_retained_callback(self):
        world = StopPlayWorld()
        def fail(name, callback_fn):
            world._physics_functions[name] = callback_fn
            raise ValueError('register failed')
        world.add_physics_callback = fail
        runtime = self.runtime(world)
        with self.assertRaisesRegex(ValueError, 'register failed'):
            asyncio.run(runtime.start(None))
        runtime.close()
        world.play()
        self.assertFalse(world._physics_callback_functions)


class ConstructorTests(unittest.TestCase):
    def test_deferred_constructor_restores_flag_before_await(self):
        async def scenario():
            with patch.object(builtins,'ISAAC_LAUNCHED_FROM_TERMINAL',False,create=True):
                def ctor(**kw):
                    if not builtins.ISAAC_LAUNCHED_FROM_TERMINAL: raise RuntimeError('nested update')
                    return kw
                self.assertEqual(construct_world_deferred(ctor,stage_units_in_meters=1),{'stage_units_in_meters':1})
                self.assertFalse(builtins.ISAAC_LAUNCHED_FROM_TERMINAL)
                await asyncio.sleep(0)
                self.assertFalse(builtins.ISAAC_LAUNCHED_FROM_TERMINAL)
        asyncio.run(scenario())

    def test_constructor_exception_restores_flag(self):
        with patch.object(builtins,'ISAAC_LAUNCHED_FROM_TERMINAL',False,create=True):
            with self.assertRaises(ValueError): construct_world_deferred(Mock(side_effect=ValueError()))
            self.assertFalse(builtins.ISAAC_LAUNCHED_FROM_TERMINAL)

    def test_missing_flag_is_not_left_installed(self):
        old=getattr(builtins,'ISAAC_LAUNCHED_FROM_TERMINAL',None); exists=hasattr(builtins,'ISAAC_LAUNCHED_FROM_TERMINAL')
        if exists: del builtins.ISAAC_LAUNCHED_FROM_TERMINAL
        try:
            construct_world_deferred(dict)
            self.assertFalse(hasattr(builtins,'ISAAC_LAUNCHED_FROM_TERMINAL'))
        finally:
            if exists: builtins.ISAAC_LAUNCHED_FROM_TERMINAL=old


class DeferredWindowTests(unittest.TestCase):
    def test_close_profile_is_hidden_then_destroyed_after_update(self):
        async def scenario():
            with extension_environment() as (ui,c,module):
                c.panel._show_profiles(); win=c.panel.profile_dialog
                ui.in_event=True
                c.panel._choose_profile('outputs/another_profile.toml')
                ui.in_event=False
                self.assertFalse(win.visible); self.assertFalse(win.destroyed)
                self.assertIsNone(c.panel.profile_dialog)
                for _ in range(4): await asyncio.sleep(0)
                self.assertTrue(win.destroyed)
                c.on_shutdown()
                for _ in range(4): await asyncio.sleep(0)
        asyncio.run(scenario())

    def test_dialog_replacement_does_not_destroy_the_new_window(self):
        async def scenario():
            with extension_environment() as (_,c,module):
                c.panel._show_profiles(); old=c.panel.profile_dialog
                c.panel._show_profiles(); new=c.panel.profile_dialog
                for _ in range(4): await asyncio.sleep(0)
                self.assertTrue(old.destroyed); self.assertFalse(new.destroyed)
                c.on_shutdown()
                for _ in range(4): await asyncio.sleep(0)
        asyncio.run(scenario())

    def test_shutdown_defers_root_and_dialog(self):
        async def scenario():
            with extension_environment() as (ui,c,module):
                c.panel._show_profiles(); windows=[c.window,c.panel.profile_dialog]
                ui.in_event=True; c.on_shutdown(); ui.in_event=False
                self.assertTrue(all(not x.visible and not x.destroyed for x in windows))
                for _ in range(4): await asyncio.sleep(0)
                self.assertTrue(all(x.destroyed for x in windows))
        asyncio.run(scenario())

    def test_initialization_clears_old_bundle_while_waiting(self):
        async def scenario():
            with extension_environment() as (_,c,module):
                old=bundle_(); c.bundle=old; c._refresh()
                async def build(path):
                    self.assertIsNone(c.bundle); self.assertIsNone(c.selected_id)
                    self.assertEqual(c.panel.objects, ())
                    await asyncio.sleep(0); return bundle_()
                with patch.object(module,'build_runtime',side_effect=build):
                    await c._initialize()
                old.world_updater.stop.assert_called_once_with(old.world)
                self.assertIsNot(c.bundle,old)
                c.on_shutdown()
                for _ in range(4): await asyncio.sleep(0)
        asyncio.run(scenario())


if __name__=='__main__': unittest.main(verbosity=2)
