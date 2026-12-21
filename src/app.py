import json
import csv
import random
import sys
from pathlib import Path
from typing import List, Dict, Tuple

class SoloRL:
    """Core class for the SOLO self‑supervised RL pipeline.

    The implementation is deliberately simple and uses only the Python standard library.
    It is intended as a reference and a starting point for more sophisticated models.
    """

    def __init__(self) -> None:
        self.trajectories: List[Tuple[str, str, str]] = []  # (state, action, next_state)
        self.policy: Dict[str, Dict[str, float]] = {}

    # ---------------------------------------------------------------------
    # Data loading
    # ---------------------------------------------------------------------
    def load_trajectories(self, path: str) -> None:
        """Load trajectories from a CSV or JSON file.

        CSV format: state,action,next_state (no header)
        JSON format: list of objects with keys "state", "action", "next_state"
        """
        p = Path(path)
        if not p.is_file():
            raise ValueError(f"File not found: {path}")
        if p.suffix.lower() == ".csv":
            with p.open(newline="") as f:
                reader = csv.reader(f)
                self.trajectories = [(row[0], row[1], row[2]) for row in reader if len(row) == 3]
        elif p.suffix.lower() == ".json":
            with p.open() as f:
                data = json.load(f)
                if not isinstance(data, list):
                    raise ValueError("JSON file must contain a list of trajectory objects")
                self.trajectories = [
                    (item["state"], item["action"], item["next_state"]) for item in data
                    if {"state", "action", "next_state"}.issubset(item)
                ]
        else:
            raise ValueError("Unsupported file type. Use .csv or .json")
        if not self.trajectories:
            raise ValueError("No valid trajectories loaded")

    # ---------------------------------------------------------------------
    # Self‑supervised task generation
    # ---------------------------------------------------------------------
    def generate_tasks(self) -> List[Dict[str, str]]:
        """Create a list of simple prediction tasks from the trajectories.

        Each task is a dict with keys:
        - "type": currently only "next_state_prediction"
        - "state": the observed state
        - "target": the next state that should be predicted
        """
        if not self.trajectories:
            raise ValueError("Trajectories not loaded")
        tasks = []
        for state, _, next_state in self.trajectories:
            tasks.append({"type": "next_state_prediction", "state": state, "target": next_state})
        return tasks

    # ---------------------------------------------------------------------
    # Very small on‑policy learning loop (policy gradient style)
    # ---------------------------------------------------------------------
    def _initialize_policy(self) -> None:
        """Create a uniform random policy for every observed state."""
        state_actions: Dict[str, set] = {}
        for state, action, _ in self.trajectories:
            state_actions.setdefault(state, set()).add(action)
        for state, actions in state_actions.items():
            prob = 1.0 / len(actions)
            self.policy[state] = {a: prob for a in actions}

    def train_policy(self, episodes: int = 10) -> Dict[str, Dict[str, float]]:
        """Run a toy on‑policy training loop.

        The loop samples actions according to the current policy, compares the sampled
        next_state with the true next_state from the loaded trajectories, and rewards
        correct predictions with +1. The policy is updated with a simple additive rule.
        """
        if not self.trajectories:
            raise ValueError("Trajectories not loaded")
        if not self.policy:
            self._initialize_policy()
        # Build an index for fast lookup of (state, action) -> next_state
        transition_map: Dict[Tuple[str, str], str] = {
            (s, a): ns for s, a, ns in self.trajectories
        }
        for _ in range(episodes):
            for state, action, true_next in self.trajectories:
                # Sample an action according to current policy
                actions = list(self.policy[state].keys())
                probs = list(self.policy[state].values())
                sampled_action = random.choices(actions, weights=probs, k=1)[0]
                predicted_next = transition_map.get((state, sampled_action))
                reward = 1.0 if predicted_next == true_next else 0.0
                # Simple policy update: increase prob of sampled_action if reward>0
                if reward > 0:
                    self.policy[state][sampled_action] += 0.1
                # Renormalize
                total = sum(self.policy[state].values())
                for a in self.policy[state]:
                    self.policy[state][a] /= total
        return self.policy

    # ---------------------------------------------------------------------
    # Export utilities
    # ---------------------------------------------------------------------
    def export_policy(self, path: str) -> None:
        """Write the current policy to a JSON file."""
        if not self.policy:
            raise ValueError("Policy is empty – train or initialize first")
        with Path(path).open("w") as f:
            json.dump(self.policy, f, indent=2)

# -------------------------------------------------------------------------
# Command‑line interface
# -------------------------------------------------------------------------
def _print_usage() -> None:
    print("Usage: python -m src.app <command> [options]")
    print("Commands:")
    print("  load <path>          Load trajectories from CSV/JSON")
    print("  tasks                Generate and display self‑supervised tasks")
    print("  train <episodes>     Train a simple policy (default 10 episodes)")
    print("  export <out_path>    Export the trained policy to JSON")

def main(argv: List[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        _print_usage()
        return
    rl = SoloRL()
    cmd = argv[0]
    if cmd == "load" and len(argv) == 2:
        rl.load_trajectories(argv[1])
        print(f"Loaded {len(rl.trajectories)} trajectories.")
    elif cmd == "tasks":
        tasks = rl.generate_tasks()
        print(f"Generated {len(tasks)} tasks.")
        for t in tasks[:5]:
            print(t)
    elif cmd == "train":
        episodes = int(argv[1]) if len(argv) > 1 else 10
        policy = rl.train_policy(episodes)
        print(f"Training completed. Policy size: {len(policy)} states.")
    elif cmd == "export" and len(argv) == 2:
        rl.export_policy(argv[1])
        print(f"Policy exported to {argv[1]}")
    else:
        _print_usage()

if __name__ == "__main__":
    main()
