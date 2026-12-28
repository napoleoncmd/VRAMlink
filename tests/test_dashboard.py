import unittest
from unittest.mock import call, patch

from vramlink import dashboard


class DashboardServiceTest(unittest.TestCase):
    def test_service_commands_and_status_use_qwen_coder_unit(self):
        with patch.object(dashboard, "run", return_value="inactive") as run:
            dashboard.dispatch("/start")
            dashboard.dispatch("/stop")
            with patch.object(dashboard.registry, "panel", return_value=("Inference service", "")), \
                    patch.object(dashboard, "health", return_value="Unavailable"), \
                    patch.object(dashboard, "gpu", return_value=""), \
                    patch.object(dashboard, "benchmarks", return_value=""):
                page = dashboard.snapshot()

        self.assertIn("--unit=qwen-coder.service", run.call_args_list[0].args)
        self.assertEqual(run.call_args_list[1], call("systemctl", "--user", "stop", "qwen-coder.service"))
        self.assertEqual(run.call_args_list[2], call(
            "systemctl", "--user", "show", "qwen-coder.service", "-p", "ActiveState", "--value"))
        self.assertEqual(run.call_args_list[3], call(
            "systemctl", "--user", "show", "qwen-coder.service", "-p", "InvocationID", "--value"))
        self.assertEqual(run.call_args_list[4], call(
            "journalctl", "--user", "-u", "qwen-coder.service", "-n", "25", "--no-pager"))
        self.assertIn("qwen-coder.service", page)
        self.assertIn("Start Coder", page)
