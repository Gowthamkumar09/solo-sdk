import json
import csv
import random
import sys
from pathlib import Path
from typing import Any, List, Dict, Tuple


class OfflineTrajectoryDataset:
    """Load and validate a JSONL trajectory log.

    Each non-blank line must be a JSON object with at least ``state`` and
    ``action`` keys (extra keys such as ``next_state`` or ``reward`` are kept).
    Merged in from solo-self-supervised-on-policy-rl (repo consolidation
    Phase 2); that repo is archived and this is now the maintained copy.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._steps: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {self.path}")
        with self.path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    step = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
                if not isinstance(step, dict):
                    raise ValueError(f"Line {line_no} is not a JSON object")
                if "state" not in step or "action" not in step:
                    raise ValueError(f"Missing required keys on line {line_no}")
                self._steps.append(step)

    def __len__(self) -> int:
        return len(self._steps)

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """Validated steps, in file order (a copy, so callers can't mutate us)."""
        return list(self._steps)

    def sample_task(
        self, rng: random.Random | None = None
    ) -> Tuple[Any, Any]:
        """Return a random (state, next_action) self-supervised task.

        Pass a seeded ``random.Random`` for reproducible sampling.
        """
        if len(self._steps) < 2:
            raise RuntimeError("Not enough steps to create a task")
        idx = (rng or random).randint(0, len(self._steps) - 2)
        state = self._steps[idx]["state"]
        next_action = self._steps[idx + 1]["action"]
        return state, next_action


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
        """Load trajectories from a CSV, JSON, or JSONL file.

        CSV format: state,action,next_state (no header)
        JSON format: list of objects with keys "state", "action", "next_state"
        JSONL format: one JSON object per line with "state" and "action"
            (validated by OfflineTrajectoryDataset). "next_state" is taken
            from the step when present, otherwise from the next step's
            "state"; a trailing step with neither is dropped.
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
        elif p.suffix.lower() == ".jsonl":
            steps = OfflineTrajectoryDataset(p).steps
            trajectories: List[Tuple[str, str, str]] = []
            for i, step in enumerate(steps):
                if "next_state" in step:
                    next_state = step["next_state"]
                elif i + 1 < len(steps):
                    next_state = steps[i + 1]["state"]
                else:
                    continue
                trajectories.append(
                    (str(step["state"]), str(step["action"]), str(next_state))
                )
            self.trajectories = trajectories
        else:
            raise ValueError("Unsupported file type. Use .csv, .json or .jsonl")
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
    print("  load <path>          Load trajectories from CSV/JSON/JSONL")
    print("  inspect <path> [--seed N]")
    print("                       Validate a JSONL trajectory log and show a")
    print("                       randomly sampled (state, next_action) task")
    print("  tasks                Generate and display self‑supervised tasks")
    print("  train <episodes>     Train a simple policy (default 10 episodes)")
    print("  export <out_path>    Export the trained policy to JSON")

def _inspect(path: str, seed: int | None = None) -> None:
    """CLI inspector merged from solo-self-supervised-on-policy-rl."""
    try:
        ds = OfflineTrajectoryDataset(path)
        print(f"Loaded {len(ds)} steps from {path}")
        rng = random.Random(seed) if seed is not None else None
        state, action = ds.sample_task(rng=rng)
        print("Sample task:")
        print(f"  State : {state!r}")
        print(f"  Next action (target) : {action!r}")
    except Exception as exc:
        print(f"Error: {exc}")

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
    elif cmd == "inspect" and len(argv) in (2, 4):
        seed = None
        if len(argv) == 4:
            if argv[2] != "--seed":
                _print_usage()
                return
            try:
                seed = int(argv[3])
            except ValueError:
                _print_usage()
                return
        _inspect(argv[1], seed=seed)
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
