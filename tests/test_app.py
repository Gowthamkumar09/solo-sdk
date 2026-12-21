import contextlib
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from src.app import OfflineTrajectoryDataset, SoloRL, main

class TestSoloRL(unittest.TestCase):
    def setUp(self) -> None:
        # Create a tiny CSV file with deterministic data
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.csv_path = os.path.join(self.tmp_dir.name, "traj.csv")
        with open(self.csv_path, "w") as f:
            f.write("s1,a1,s2\n")
            f.write("s2,a2,s3\n")
            f.write("s3,a1,s1\n")
        self.rl = SoloRL()
        self.rl.load_trajectories(self.csv_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_load_trajectories(self):
        self.assertEqual(len(self.rl.trajectories), 3)
        self.assertIn(("s1", "a1", "s2"), self.rl.trajectories)

    def test_generate_tasks(self):
        tasks = self.rl.generate_tasks()
        self.assertEqual(len(tasks), 3)
        self.assertEqual(tasks[0]["type"], "next_state_prediction")
        self.assertEqual(tasks[0]["state"], "s1")
        self.assertEqual(tasks[0]["target"], "s2")

    def test_train_policy(self):
        policy = self.rl.train_policy(episodes=5)
        # Policy should contain entries for each observed state
        self.assertSetEqual(set(policy.keys()), {"s1", "s2", "s3"})
        # Probabilities must sum to 1 for each state
        for probs in policy.values():
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

    def test_export_policy(self):
        self.rl.train_policy(episodes=2)
        out_path = os.path.join(self.tmp_dir.name, "policy.json")
        self.rl.export_policy(out_path)
        self.assertTrue(os.path.isfile(out_path))
        with open(out_path) as f:
            data = json.load(f)
        self.assertIsInstance(data, dict)
        self.assertIn("s1", data)

class TestOfflineTrajectoryDataset(unittest.TestCase):
    """Merged from solo-self-supervised-on-policy-rl (Phase 2), plus
    non-object/blank-line validation, seeded sampling, SoloRL JSONL
    loading, and the CLI inspector."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp_dir.name) / "traj.jsonl"
        steps = [
            {"state": "s0", "action": "a0"},
            {"state": "s1", "action": "a1"},
            {"state": "s2", "action": "a2"},
        ]
        self.path.write_text(
            "".join(json.dumps(step) + "\n" for step in steps), encoding="utf-8"
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _write(self, name, text):
        path = Path(self.tmp_dir.name) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_success(self):
        ds = OfflineTrajectoryDataset(self.path)
        self.assertEqual(len(ds), 3)
        self.assertEqual(ds.steps[0], {"state": "s0", "action": "a0"})

    def test_blank_lines_skipped(self):
        path = self._write(
            "blank.jsonl",
            '{"state":"s0","action":"a0"}\n\n{"state":"s1","action":"a1"}\n',
        )
        self.assertEqual(len(OfflineTrajectoryDataset(path)), 2)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            OfflineTrajectoryDataset(Path(self.tmp_dir.name) / "nope.jsonl")

    def test_missing_keys(self):
        bad = self._write("bad.jsonl", '{"state":"s"}\n')
        with self.assertRaises(ValueError):
            OfflineTrajectoryDataset(bad)

    def test_invalid_json(self):
        bad = self._write("bad.jsonl", "not a json\n")
        with self.assertRaises(ValueError):
            OfflineTrajectoryDataset(bad)

    def test_non_object_line(self):
        bad = self._write("bad.jsonl", '["s0", "a0"]\n')
        with self.assertRaises(ValueError):
            OfflineTrajectoryDataset(bad)

    def test_sample_task(self):
        ds = OfflineTrajectoryDataset(self.path)
        state, action = ds.sample_task()
        self.assertIn(state, ["s0", "s1"])
        self.assertIn(action, ["a1", "a2"])

    def test_sample_task_seeded_is_reproducible(self):
        ds = OfflineTrajectoryDataset(self.path)
        first = ds.sample_task(rng=random.Random(42))
        second = ds.sample_task(rng=random.Random(42))
        self.assertEqual(first, second)

    def test_not_enough_steps(self):
        single = self._write(
            "single.jsonl", json.dumps({"state": "s", "action": "a"}) + "\n"
        )
        ds = OfflineTrajectoryDataset(single)
        with self.assertRaises(RuntimeError):
            ds.sample_task()

    def test_solo_rl_loads_jsonl(self):
        rl = SoloRL()
        rl.load_trajectories(str(self.path))
        # next_state inferred from the following step; trailing step dropped
        self.assertEqual(
            rl.trajectories, [("s0", "a0", "s1"), ("s1", "a1", "s2")]
        )

    def test_solo_rl_loads_jsonl_with_next_state(self):
        path = self._write(
            "explicit.jsonl",
            '{"state":"s0","action":"a0","next_state":"sx"}\n'
            '{"state":"s1","action":"a1","next_state":"sy"}\n',
        )
        rl = SoloRL()
        rl.load_trajectories(str(path))
        self.assertEqual(
            rl.trajectories, [("s0", "a0", "sx"), ("s1", "a1", "sy")]
        )

    def test_cli_inspect(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["inspect", str(self.path), "--seed", "42"])
        text = out.getvalue()
        self.assertIn(f"Loaded 3 steps from {self.path}", text)
        self.assertIn("Sample task:", text)
        self.assertIn("Next action (target)", text)

    def test_cli_inspect_invalid_file_reports_error(self):
        bad = self._write("bad.jsonl", "not a json\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["inspect", str(bad)])
        self.assertIn("Error:", out.getvalue())


if __name__ == "__main__":
    unittest.main()
