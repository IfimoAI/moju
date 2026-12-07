# Environment

Recorded before any comparison run. `pip-freeze.txt` in this folder is the full freeze.

- Python 3.12.15, virtual environment `.venv` in the v2 worktree.
- `moju==2.5.0` installed from PyPI. The import path is the environment's `site-packages`, not the repository source.
- Certifier `lean-no` 0.1.0 installed editable from the local checkout at commit `37e934e27391857f101d8ea3e202fd6576a08db9` (`37e934e`, "update LICENSE"), so `repo_path` resolves into that checkout (a non-editable wheel install pointed `repo_path` at `site-packages`).
- `models/poisson_1d/solution.pt` SHA-256 `8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6`.
- `models/helmholtz_1d/solution.pt` SHA-256 `8d5b1d63b6d6b72f90b9e3f967236093077799f2ac0fd86ba397a85358ea41b1`.
