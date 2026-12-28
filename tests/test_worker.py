from pathlib import Path
import unittest
from unittest.mock import patch

from vramlink import worker


class WorkerTest(unittest.TestCase):
    @patch.object(worker, "settings", return_value=("user@192.0.2.2", "eth1"))
    @patch.object(worker.subprocess, "check_output")
    def test_direct_only(self, route, settings):
        route.return_value = "192.0.2.2 dev eth1 src 192.0.2.1"
        self.assertEqual(worker.checked_target(), "user@192.0.2.2")
        for route.return_value in ("via 192.0.2.3 dev eth1", "dev eth10", ""):
            with self.assertRaises(ValueError):
                worker.checked_target()

    @patch.object(Path, "exists", return_value=True)
    @patch.object(Path, "read_text")
    def test_invalid_settings(self, read, exists):
        for read.return_value in ('{"worker":"-x@192.0.2.2","interface":"eth1"}',
                                  '{"worker":"a@999.0.0.1","interface":"eth1"}', '{}'):
            with self.assertRaises(ValueError):
                worker.settings()
