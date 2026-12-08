# Environment

Recorded before any comparison run. `pip-freeze.txt` in this folder is the full freeze.

- Python 3.12.15, virtual environment `.venv` in the v2 worktree.
- `moju==2.5.0` installed from PyPI. The import path is the environment's `site-packages`, not the repository source.
- Certifier `lean-no` 0.1.0 installed editable from the local checkout at commit `37e934e27391857f101d8ea3e202fd6576a08db9` (`37e934e`, "update LICENSE"), so `repo_path` resolves into that checkout (a non-editable wheel install pointed `repo_path` at `site-packages`).
- `models/burgers_1d/solution.pt` SHA-256 `9cae654da9f939836d5848dd4b898e161602fe4ed3bb67335d2d769d11061e58`.
