"""Strakeline S4: reference-relation registry fixtures (IDs 2901–2930)."""

from __future__ import annotations

from typing import Any, Dict, List

from moju.monitor.reference_registry import ReferenceRelationRegistry, check_reference

# Deterministic fixture table: id → (relation, values, expected_status)
# Primary 2901–2915; confirmation 2916–2930.
FIXTURES: Dict[int, Dict[str, Any]] = {
    # --- primary: St in-band ---
    2901: {"name": "cylinder_st_re_v1", "values": {"Re": 60.0, "St": 0.137}, "expect": "in_band"},
    2902: {"name": "cylinder_st_re_v1", "values": {"Re": 100.0, "St": 0.167}, "expect": "in_band"},
    2903: {"name": "cylinder_st_re_v1", "values": {"Re": 150.0, "St": 0.182}, "expect": "in_band"},
    # St out-of-band (still valid Re)
    2904: {"name": "cylinder_st_re_v1", "values": {"Re": 100.0, "St": 0.05}, "expect": "out_of_band"},
    2905: {"name": "cylinder_st_re_v1", "values": {"Re": 80.0, "St": 0.35}, "expect": "out_of_band"},
    2906: {"name": "cylinder_st_re_v1", "values": {"Re": 120.0, "St": 0.00}, "expect": "out_of_band"},
    # St outside validity
    2907: {"name": "cylinder_st_re_v1", "values": {"Re": 20.0, "St": 0.12}, "expect": "outside_validity_range"},
    2908: {"name": "cylinder_st_re_v1", "values": {"Re": 300.0, "St": 0.20}, "expect": "outside_validity_range"},
    # Cd in-band
    2909: {"name": "cylinder_cd_re_v1", "values": {"Re": 50.0, "Cd": 1.30}, "expect": "in_band"},
    2910: {"name": "cylinder_cd_re_v1", "values": {"Re": 100.0, "Cd": 1.20}, "expect": "in_band"},
    2911: {"name": "cylinder_cd_re_v1", "values": {"Re": 180.0, "Cd": 1.10}, "expect": "in_band"},
    # Cd out-of-band
    2912: {"name": "cylinder_cd_re_v1", "values": {"Re": 100.0, "Cd": 0.20}, "expect": "out_of_band"},
    2913: {"name": "cylinder_cd_re_v1", "values": {"Re": 80.0, "Cd": 5.00}, "expect": "out_of_band"},
    # Cd outside validity
    2914: {"name": "cylinder_cd_re_v1", "values": {"Re": 10.0, "Cd": 1.5}, "expect": "outside_validity_range"},
    2915: {"name": "cylinder_cd_re_v1", "values": {"Re": 500.0, "Cd": 1.0}, "expect": "outside_validity_range"},
    # --- confirmation (distinct points) ---
    2916: {"name": "cylinder_st_re_v1", "values": {"Re": 70.0, "St": 0.148}, "expect": "in_band"},
    2917: {"name": "cylinder_st_re_v1", "values": {"Re": 110.0, "St": 0.171}, "expect": "in_band"},
    2918: {"name": "cylinder_st_re_v1", "values": {"Re": 160.0, "St": 0.184}, "expect": "in_band"},
    2919: {"name": "cylinder_st_re_v1", "values": {"Re": 90.0, "St": 0.01}, "expect": "out_of_band"},
    2920: {"name": "cylinder_st_re_v1", "values": {"Re": 130.0, "St": 0.40}, "expect": "out_of_band"},
    2921: {"name": "cylinder_st_re_v1", "values": {"Re": 55.0, "St": 0.50}, "expect": "out_of_band"},
    2922: {"name": "cylinder_st_re_v1", "values": {"Re": 40.0, "St": 0.15}, "expect": "outside_validity_range"},
    2923: {"name": "cylinder_st_re_v1", "values": {"Re": 250.0, "St": 0.19}, "expect": "outside_validity_range"},
    2924: {"name": "cylinder_cd_re_v1", "values": {"Re": 60.0, "Cd": 1.25}, "expect": "in_band"},
    2925: {"name": "cylinder_cd_re_v1", "values": {"Re": 120.0, "Cd": 1.15}, "expect": "in_band"},
    2926: {"name": "cylinder_cd_re_v1", "values": {"Re": 200.0, "Cd": 1.05}, "expect": "in_band"},
    2927: {"name": "cylinder_cd_re_v1", "values": {"Re": 90.0, "Cd": 0.10}, "expect": "out_of_band"},
    2928: {"name": "cylinder_cd_re_v1", "values": {"Re": 150.0, "Cd": 4.00}, "expect": "out_of_band"},
    2929: {"name": "cylinder_cd_re_v1", "values": {"Re": 5.0, "Cd": 2.0}, "expect": "outside_validity_range"},
    2930: {"name": "cylinder_cd_re_v1", "values": {"Re": 1000.0, "Cd": 0.8}, "expect": "outside_validity_range"},
}

PRIMARY = list(range(2901, 2916))
CONFIRMATION = list(range(2916, 2931))


def _run_id(fid: int) -> Dict[str, Any]:
    fx = FIXTURES[fid]
    out = check_reference(fx["name"], fx["values"])
    return {"id": fid, "expect": fx["expect"], "status": out["status"], "ok": out["status"] == fx["expect"]}


def evaluate_set(ids: List[int]) -> Dict[str, Any]:
    rows = [_run_id(i) for i in ids]
    by = {"in_band": [], "out_of_band": [], "outside_validity_range": []}
    for r in rows:
        by[r["expect"]].append(r["ok"])
    def _rate(xs):
        return (sum(xs) / len(xs)) if xs else 1.0
    criteria = {
        "S4A": _rate(by["in_band"]) == 1.0,
        "S4B": _rate(by["out_of_band"]) == 1.0,
        "S4C": _rate(by["outside_validity_range"]) == 1.0,
    }
    return {
        "n": len(rows),
        "rates": {k: _rate(v) for k, v in by.items()},
        "criteria": criteria,
        "pass": all(criteria.values()),
        "failures": [r for r in rows if not r["ok"]],
    }


def test_registry_loads():
    reg = ReferenceRelationRegistry.load_all()
    assert "cylinder_st_re_v1" in reg.names()
    assert "cylinder_cd_re_v1" in reg.names()


def test_primary_s4():
    out = evaluate_set(PRIMARY)
    assert out["pass"], out["failures"]


def test_confirmation_s4():
    out = evaluate_set(CONFIRMATION)
    assert out["pass"], out["failures"]
