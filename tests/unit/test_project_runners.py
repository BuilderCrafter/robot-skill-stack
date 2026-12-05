"""SDK-free dispatch and native acceptance-result handling."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import run_all_regressions as runner


class ProjectRunnerTests(unittest.TestCase):
    def test_unit_only_runs_architecture_and_discovery_with_host_python(self):
        with patch.object(runner.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            with redirect_stdout(StringIO()):
                self.assertEqual(runner.main(["--unit-only"]), 0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 2)
        self.assertTrue(all(command[0] == sys.executable for command in commands))
        self.assertEqual(Path(commands[0][1]).name, "check_architecture.py")
        self.assertIn("discover", commands[1])

    def test_native_success_requires_exit_zero_and_pass_result(self):
        for code, status, expected in ((0, "PASS", 0), (139, "PASS", 1),
                                       (0, "FAIL", 1), (0, "unmeasured", 1),
                                       (0, "invalid_json", 1), (0, None, 1)):
            with self.subTest(code=code, status=status):
                outcomes = iter([(code, status)])

                def child(command, **kwargs):
                    result = Path(command[command.index("--result") + 1])
                    # Later successful scenarios must not hide a failure in the first.
                    exit_code, outcome = next(outcomes, (0, "PASS"))
                    if outcome == "unmeasured":
                        result.write_text('{"status": "PASS", "metrics": {}}')
                    elif outcome == "invalid_json":
                        result.write_text('{')
                    elif outcome is not None:
                        result.write_text(json.dumps({"status": outcome, "metrics": {"samples": 3}}))
                    return subprocess.CompletedProcess(command, exit_code)

                with patch.object(runner.subprocess, "run", side_effect=child), redirect_stdout(StringIO()):
                    self.assertEqual(runner.main(["--group", "global"]), expected)
