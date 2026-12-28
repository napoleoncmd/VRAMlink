import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vramlink import dashboard
from vramlink import registry as r
from vramlink import setup_opencode as setup


class RegistryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        paths = patch.multiple(r, MODELS=Path(tmp.name), STORE=Path(tmp.name)/"runs", progress="")
        paths.start()
        self.addCleanup(paths.stop)

    def test_migrate_alias(self):
        entry = {"name": "Old", "limit": {"context": 16384}}
        config = {"model": "local/qwen3-coder", "provider": {
            "local": {"models": {"qwen3-coder": entry}}}}
        config["small_model"] = config["model"]
        path = r.MODELS / "opencode.json"
        path.write_text(json.dumps(config))
        with patch.object(setup, "OPENCODE", path):
            setup.configure()
            setup.configure()
        entry["name"] = "Local inference"
        config["model"] = config["small_model"] = "local/local-inference"
        config["provider"]["local"]["models"] = {"local-inference": entry}
        self.assertEqual(json.loads(path.read_text()), config)

    def test_alias_conflict_preserves_config(self):
        path = r.MODELS / "opencode.json"
        models = {"qwen3-coder": {}, "local-inference": {}}
        original = json.dumps({"provider": {"local": {"models": models}}})
        path.write_text(original)
        with patch.object(setup, "OPENCODE", path), self.assertRaises(SystemExit):
            setup.configure()
        self.assertEqual(path.read_text(), original)

    def test_switch(self):
        name = "local test.gguf"
        (r.MODELS / name).touch()
        with patch.object(dashboard, "run", return_value="active") as run:
            with self.assertRaises(ValueError):
                dashboard.dispatch("/load/unknown")
            run.assert_not_called()
            dashboard.dispatch("/load/" + r.key(name))
            self.assertEqual(run.call_args_list[1].args, tuple(dashboard.ACTIONS["/stop"]))
            self.assertIn("--setenv=INFERENCE_MODEL=" + name, run.call_args.args)

    def test_repeat_and_mismatch(self):
        (r.MODELS / r.DEFAULT).touch()
        single = {"results": [{"ttft": 0.1, "timings": {"predicted_per_second": 180.08}}]}
        sample = "\n".join(map(json.dumps, [single] * 3 + [{"aggregate_tps": 240}]))
        with patch.object(r.subprocess, "check_output", return_value=sample) as bench:
            for ident in ("wrong", "one", "two"):
                path = r.MODELS / (r.DEFAULT if ident != "wrong" else "other")
                replies = [io.BytesIO(b'{"status":"ok"}'),
                           io.BytesIO(json.dumps(dict(model_path=str(path))).encode())]
                with patch.dict(r.os.environ, INVOCATION_ID=ident), patch.object(
                        r.urllib.request, "urlopen", side_effect=replies):
                    r.monitor(r.DEFAULT)
            self.assertEqual(bench.call_count, 1)
            title, panel = r.panel("two", "active")
            self.assertEqual(title, r.DEFAULT)
            self.assertIn("history (2)", panel)
            self.assertIn("180.08 tok/s", panel.split("<details>")[0])
            self.assertIn("Cannot verify", panel)

    def test_download(self):
        for data in (b"invalid", b"valid"):
            with patch.dict(r.CATALOG, {r.DEFAULT: (1, r.hashlib.sha256(b"valid").hexdigest())}), patch.object(
                    r.urllib.request, "urlopen", return_value=io.BytesIO(data)):
                r.download_lock.acquire()
                r.download(r.DEFAULT)
                self.assertEqual(r.DEFAULT in r.installed(), data == b"valid")
