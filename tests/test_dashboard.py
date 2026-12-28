import unittest
from unittest.mock import call, patch
import tempfile
from pathlib import Path

from vramlink import dashboard, profile


class DashboardServiceTest(unittest.TestCase):
    def test_apply_profile_persists_and_restarts_active_service(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(profile, "STORE", Path(directory) / "inference.json"), \
                patch.object(dashboard, "run", side_effect=("active", "", "")) as run:
            result = dashboard.dispatch("/profile", {
                "context_per_slot": 128000, "parallel_slots": 1,
                "primary_split": 50, "cache_type": "q8_0",
            })
            self.assertIn("restarting", result)
            self.assertEqual(profile.load()["context_per_slot"], 128000)
            self.assertEqual(run.call_args_list[1], call(
                "systemctl", "--user", "stop", dashboard.UNIT))
            self.assertEqual(run.call_args_list[2], call(*dashboard.ACTIONS["/start"]))

    def test_service_commands_and_status_use_local_inference_unit(self):
        with patch.object(dashboard, "run", return_value="inactive") as run:
            dashboard.dispatch("/start")
            dashboard.dispatch("/stop")
            with patch.object(dashboard.registry, "panel", return_value=("Inference service", "")), \
                    patch.object(dashboard, "health", return_value="Unavailable"), \
                    patch.object(dashboard, "gpu", return_value=""), \
                    patch.object(dashboard, "benchmarks", return_value=""):
                page = dashboard.snapshot()

        self.assertIn("--unit=local-inference.service", run.call_args_list[0].args)
        launcher = dashboard.ROOT / "scripts" / "serve-inference.sh"
        self.assertTrue(launcher.is_file())
        self.assertEqual(run.call_args_list[0].args[-1], str(launcher))
        self.assertEqual(run.call_args_list[1], call("systemctl", "--user", "stop", "local-inference.service"))
        self.assertEqual(run.call_args_list[2], call(
            "systemctl", "--user", "show", "local-inference.service", "-p", "ActiveState", "--value"))
        self.assertEqual(run.call_args_list[3], call(
            "systemctl", "--user", "show", "local-inference.service", "-p", "InvocationID", "--value"))
        self.assertEqual(run.call_args_list[4], call(
            "journalctl", "--user", "-u", "local-inference.service", "-n", "25", "--no-pager"))
        self.assertIn("local-inference.service", page)
        self.assertIn("Start inference", page)
