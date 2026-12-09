"""The Well sample loader (skip when files unavailable)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional


def load_sample(
    name: str,
    *,
    root: Optional[str] = None,
    index: int = 0,
) -> Dict[str, Any]:
    """Load a The-Well-like sample into a Moju state mapping."""
    base = Path(root or Path.home() / ".cache" / "moju" / "the_well")
    for ext in (".npz", ".h5", ".hdf5"):
        path = base / name / f"sample_{index}{ext}"
        if path.is_file():
            from moju.datasets.pdebench import _load_path

            return _load_path(path)
    raise FileNotFoundError(
        f"The Well sample not found under {base / name}."
    )
