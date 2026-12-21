# SOLO SDK

> **Created by VYNTRIX AI** — Autonomous Multi-Language Software Engineering Platform (`Gowthamkumar09/VYNTRIX`)

## 1. Project Description
Python SDK for self‑supervised on‑policy reinforcement learning from offline trajectories.

## 2. Problem Statement
RL research often stalls because building or simulating environments is costly; existing tools need high‑quality offline data and struggle with rare events.

## 3. Proposed Solution
Provide a lightweight, pure‑Python SDK that turns offline interaction logs into self‑supervised tasks and runs a simple on‑policy learning loop without external dependencies.

## 4. Key Features
- Load trajectories from CSV or JSON
- Generate self‑supervised reward signals
- Run a basic policy gradient loop
- Export trained policy as JSON
- Extensible hooks for custom models

## 5. Technology Stack
- Python 3.11
- Standard Library

## 6. Architecture
Modular source/test layout implemented cleanly in **PYTHON**. See [ARCHITECTURE.md](./ARCHITECTURE.md) for component boundaries.

## 7. Directory Structure
- `requirements.txt`
- `src/__init__.py`
- `src/app.py`
- `tests/__init__.py`
- `tests/test_app.py`
- `vyntrix.meta.json`

## 8. Installation
```bash
python --version # stdlib Python 3.11+, zero external pip packages
```

## 9. Configuration
No external proprietary runtime dependencies are required by default.

## 10. Environment Variables
- `PORT` (optional for HTTP services, default `3000`)
- `HOST` (optional for HTTP services, default `127.0.0.1`)

## 11. Execution Instructions
```bash
python -m src.app
```

## 12. Usage Examples
Run the executable command above or inspect source entrypoints listed in Directory Structure.

## 13. API Documentation
## SoloRL class
- `load_trajectories(path: str) -> None`: reads a CSV or JSON file containing a list of state‑action‑next_state tuples.
- `generate_tasks() -> List[Dict]`: creates simple self‑supervised tasks (e.g., next‑state prediction) from the loaded data.
- `train_policy(episodes: int = 10) -> Dict`: runs a toy on‑policy loop updating a stochastic policy stored as a dict `{state: {action: prob}}`.
- `export_policy(path: str) -> None`: writes the policy dict to a JSON file.
All methods raise `ValueError` on malformed input.

## 14. Testing Instructions
```bash
python -m unittest discover -s tests -v
```

## 15. Screenshots & Demo Verification
Build and test logs are captured directly in the VYNTRIX Control Center upon verification.

## 16. Security Considerations
Inputs are validated at entry boundaries, no hardcoded secrets are stored, and tests verify failure paths. See [SECURITY.md](./SECURITY.md).

## 17. Known Limitations
Standalone single-node local workspace module unless paired with external cloud deployment credentials.

## 18. Future Improvements
- Extended benchmark coverage and automated release packaging via VYNTRIX Continuous Maintenance.

## 19. Contribution Guidelines
See [CONTRIBUTING.md](./CONTRIBUTING.md) and open Pull Requests verified with automated checks.

## 20. License
MIT License — Created by VYNTRIX AI.
