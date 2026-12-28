import json
from pathlib import Path
import tempfile
import unittest

from vramlink import profile


class ProfileTest(unittest.TestCase):
    def test_defaults_match_launcher_values(self):
        self.assertEqual(profile.validate({}), {
            "context_per_slot": 250000, "parallel_slots": 1,
            "primary_split": 50, "cache_type": "q8_0",
        })

    def test_rejects_unsafe_or_invalid_values(self):
        for field, value in (("context_per_slot", 300000), ("parallel_slots", 3),
                             ("primary_split", 90), ("cache_type", "q4_0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                profile.validate({field: value})

    def test_save_load_and_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "inference.json"
            observations = Path(directory) / "observations.jsonl"
            settings = profile.save({"context_per_slot": 64000, "parallel_slots": 2,
                                     "primary_split": 45, "cache_type": "f16"}, store)
            self.assertEqual(profile.load(store), settings)
            profile.record(settings, 4, "worked", "long task completed", observations)
            row, = profile.recent(observations)
            self.assertEqual(row["profile"], settings)
            self.assertEqual(row["rating"], 4)
            self.assertEqual(row["compaction"], "worked")
            self.assertEqual(json.loads(observations.read_text())["note"], "long task completed")


if __name__ == "__main__":
    unittest.main()
