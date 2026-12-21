import json
import os
import tempfile
import unittest
from src.app import SoloRL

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

if __name__ == "__main__":
    unittest.main()
