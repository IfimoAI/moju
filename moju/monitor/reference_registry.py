"""
Versioned literature reference-relation registry (Strakeline S4).

Statuses:
  - in_band / out_of_band — parameters inside the registered validity range
  - outside_validity_range — not a fail; relation does not apply
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent / "reference_data"


class ReferenceRelationRegistry:
    def __init__(self, entries: Mapping[str, Mapping[str, Any]]):
        self._entries = {k: dict(v) for k, v in entries.items()}

    @classmethod
    def load(cls, name: str) -> "ReferenceRelationRegistry":
        path = DATA_DIR / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Unknown reference relation: {name} ({path})")
        data = json.loads(path.read_text())
        return cls({data["name"]: data})

    @classmethod
    def load_all(cls) -> "ReferenceRelationRegistry":
        entries: Dict[str, Any] = {}
        for path in sorted(DATA_DIR.glob("*.json")):
            data = json.loads(path.read_text())
            entries[data["name"]] = data
        return cls(entries)

    def get(self, name: str) -> Mapping[str, Any]:
        if name not in self._entries:
            raise KeyError(name)
        return self._entries[name]

    def names(self) -> List[str]:
        return sorted(self._entries)


def _in_validity(entry: Mapping[str, Any], values: Mapping[str, Any]) -> bool:
    for key, bounds in (entry.get("validity") or {}).items():
        if key not in values:
            return False
        lo, hi = float(bounds[0]), float(bounds[1])
        v = float(values[key])
        if not (lo <= v <= hi):
            return False
    return True


def _predict_st(entry: Mapping[str, Any], Re: float) -> float:
    p = entry["predictor"]
    if p["type"] == "affine_inv_re":
        return float(p["a"] * (1.0 - float(p["b"]) / Re))
    raise ValueError(f"Unknown predictor type: {p['type']}")


def _cd_envelope(entry: Mapping[str, Any], Re: float) -> Tuple[float, float]:
    band = entry["band"]
    if band["type"] != "log_re_envelope":
        raise ValueError(f"Unknown band type: {band['type']}")
    mn = band["cd_min"]
    mx = band["cd_max"]
    cd_min = float(mn["c0"]) * (Re ** float(mn["c1"]))
    cd_max = float(mx["c0"]) * (Re ** float(mx["c1"]))
    if cd_min > cd_max:
        cd_min, cd_max = cd_max, cd_min
    return cd_min, cd_max


def check_reference(
    name: str,
    values: Mapping[str, Any],
    *,
    registry: Optional[ReferenceRelationRegistry] = None,
) -> Dict[str, Any]:
    """
    Evaluate declared values against a registered literature relation.

    Returns status, band, citation, validity (and predicted centre when applicable).
    """
    reg = registry if registry is not None else ReferenceRelationRegistry.load(name)
    entry = reg.get(name)
    citation = entry.get("citation")
    validity = entry.get("validity")
    base: Dict[str, Any] = {
        "name": name,
        "citation": citation,
        "validity": validity,
        "quantity": entry.get("quantity"),
    }
    if not _in_validity(entry, values):
        base["status"] = "outside_validity_range"
        return base

    qty = entry["quantity"]
    if qty == "St":
        Re = float(values["Re"])
        St = float(values["St"])
        pred = _predict_st(entry, Re)
        tol = float(entry["predictor"]["tol_abs"])
        lo, hi = pred - tol, pred + tol
        base["band"] = [lo, hi]
        base["predicted"] = pred
        base["status"] = "in_band" if lo <= St <= hi else "out_of_band"
        return base

    if qty == "Cd":
        Re = float(values["Re"])
        Cd = float(values["Cd"])
        lo, hi = _cd_envelope(entry, Re)
        base["band"] = [lo, hi]
        base["status"] = "in_band" if lo <= Cd <= hi else "out_of_band"
        return base

    raise ValueError(f"Unsupported quantity in {name}: {qty}")


__all__ = [
    "DATA_DIR",
    "ReferenceRelationRegistry",
    "check_reference",
]
