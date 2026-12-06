"""Contract regressions for native 5.1 callback retention and async UI teardown."""
import time
import asyncio
import builtins
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from robot_skill_stack.integrations.isaac.config import load_scene_config
from robot_skill_stack.integrations.isaac.observation_runtime import ObservationRuntime
from robot_skill_stack.integrations.isaac.runtime_lifecycle import construct_world_deferred
from robot_skill_stack.world.model.provider import ObservationBatch
from robot_skill_stack.world.model.updater import WorldModelUpdater
from robot_skill_stack.world.model.world_model import WorldModel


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
    def setUp(self):
        timeline = Mock()
        sdk = patch.dict('sys.modules', {'omni': SimpleNamespace(timeline=timeline), 'omni.timeline': timeline})
        sdk.start()
        self.addCleanup(sdk.stop)

    def runtime(self, world, hz=None):
        config = load_scene_config('config/scenes/playground.toml')
        config = replace(config, world=replace(config.world, provider='ground_truth', update_hz=hz),
                         spatial_mapping=replace(config.spatial_mapping, source='ground_truth'))
        updater = WorldModelUpdater(WorldModel(), provider())
        runtime = ObservationRuntime(world, config, updater)
        # These tests drive physics callbacks only. Kit updates and mapping are idle.
        runtime._prepare_sources = AsyncMock()
        runtime.spatial_mapping = Mock()
        self.addCleanup(runtime.close)
        return runtime

    def test_ground_truth_cadence_uses_physics_time(self):
        for hz, expected in ((None, 120), (5, 10), (10, 20)):
            with self.subTest(hz=hz):
                world = StopPlayWorld()
                runtime = self.runtime(world, hz)
                asyncio.run(runtime.start(Mock()))
                for _ in range(120):
                    world.tick(1/60)
                self.assertEqual(runtime.updater.update_count, 1 + expected)  # Includes startup.

    def test_reinit_after_stop_preserves_foreign_callback_and_retires_old_provider(self):
        world, foreign = StopPlayWorld(), Mock()
        world.add_physics_callback('other_extension', foreign)
        for _ in range(20):
            runtime = self.runtime(world)
            asyncio.run(runtime.start(Mock()))
            with self.assertRaisesRegex(RuntimeError, 'started'):
                asyncio.run(runtime.start(Mock()))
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
            asyncio.run(runtime.start(Mock()))
        runtime.close()
        self.assertIs(world._physics_functions['world_model_updater'], foreign)

    def test_registration_failure_erases_partial_retained_callback(self):
        world = StopPlayWorld()
        def fail(name, callback_fn):
            world._physics_functions[name] = callback_fn
            raise ValueError('register failed')
        world.add_physics_callback = fail
        runtime = self.runtime(world)
        with self.assertRaisesRegex(ValueError, 'register failed'):
            asyncio.run(runtime.start(Mock()))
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

if __name__=='__main__': unittest.main(verbosity=2)
