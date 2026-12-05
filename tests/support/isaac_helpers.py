"""Headless entry point for acceptance scenarios using ordinary Kit updates."""
import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


async def until(predicate, description, timeout=12.):
    import omni.kit.app

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        await omni.kit.app.get_app().next_update_async()


def run_scene(scene, evaluate):
    parser = argparse.ArgumentParser(description=evaluate.__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--headless', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if np.__version__ != '1.26.4':
        raise RuntimeError(f'Expected the project NumPy 1.26.4, found {np.__version__}')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.headless})
    metrics, error, status = {}, None, 'FAIL'
    try:
        import omni.usd
        from isaacsim.core.utils.stage import is_stage_loading, open_stage
        from tests.support.isaac_async import run_kit_coroutine

        if not open_stage(str(ROOT / 'scenes' / scene)):
            raise RuntimeError(f'Could not open {scene}')
        for _ in range(600):
            if not is_stage_loading():
                break
            app.update()
        else:
            raise TimeoutError(f'Loading {scene}')
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        run_kit_coroutine(evaluate(stage, metrics), app)
        if not metrics:
            raise RuntimeError('Scenario returned without measurements')
        status = 'PASS'
    except BaseException:
        error = traceback.format_exc()
        print(error, flush=True)
    finally:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(dict(status=status, metrics=metrics, error=error), indent=2, allow_nan=False) + '\n')
        app.close()
    return int(error is not None)
