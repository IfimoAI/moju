"""PDEBench sample loader (download on demand; skip in CI when unavailable)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def load_sample(
    name: str,
    *,
    root: Optional[str] = None,
    index: int = 0,
) -> Dict[str, Any]:
    """
    Load a PDEBench-like sample into a Moju ``state_pred`` mapping.

    Looks for ``{root}/{name}/sample_{index}.npz`` or ``.h5``. Does not download
    unless ``MOJU_DATASETS_DOWNLOAD=1`` and a known URL map is configured later.
    """
    base = Path(root or Path.home() / ".cache" / "moju" / "pdebench")
    for ext in (".npz", ".h5", ".hdf5"):
        path = base / name / f"sample_{index}{ext}"
        if path.is_file():
            return _load_path(path)
    raise FileNotFoundError(
        f"PDEBench sample not found under {base / name}. "
        "Place a sample_*.npz there or set root=..."
    )


def _load_path(path: Path) -> Dict[str, Any]:
    import numpy as np

    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        if hasattr(data, "files"):
            return {k: np.asarray(data[k]) for k in data.files}
        raise ValueError(f"Unexpected npz structure in {path}")
    # h5 optional
    import h5py

    out: Dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        for k in f.keys():
            out[str(k)] = np.asarray(f[k])
    return out
