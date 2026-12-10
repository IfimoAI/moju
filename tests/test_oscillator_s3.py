"""Strakeline S3: oscillator implied C_m, C_v."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from moju.monitor import OscillatorSpec, ResidualEngine, audit, stokes_wang_coefficients

SEEDS_P = list(range(2841, 2871))
SEEDS_C = list(range(2871, 2900 + 1))
RHO, D = 1.0, 1.0
NT = 512
DT = 1.0 / NT
SIGMAS = (1e-4, 1e-3)
NOISE_KINDS = ("white", "pink")
# Coverage band: 0.90 - 2√(p(1-p)/n) with p=0.9, n= trials per set (~120+)
# Evaluated in script; unit tests check machinery.


def _pink(rng: np.random.Generator, n: int) -> np.ndarray:
    w = rng.normal(0.0, 1.0, size=n)
    f = np.fft.rfftfreq(n)
    f = np.maximum(f, 1.0 / n)
    scale = 1.0 / np.sqrt(f)
    scale[0] = 0.0
    y = np.fft.irfft(np.fft.rfft(w) * scale, n=n)
    y = y / (float(np.std(y)) + 1e-30)
    return y


def _add_noise(y: np.ndarray, seed: int, sigma: float, kind: str) -> np.ndarray:
    if sigma <= 0.0:
        return y
    rng = np.random.default_rng(seed)
    amp = sigma * float(np.std(y) + 1e-30)
    if kind == "pink":
        return y + amp * _pink(rng, y.size)
    return y + rng.normal(0.0, amp, size=y.shape)


def _force(y: np.ndarray, Cm: float, Cv: float, U: Optional[float] = None) -> Tuple[np.ndarray, float]:
    ydot = np.gradient(y, DT)
    yddot = np.gradient(ydot, DT)
    md = RHO * np.pi * D**2 / 4.0
    if U is None:
        U = float(np.sqrt(np.mean(ydot**2)) or 1.0)
    F = -Cm * md * yddot - Cv * (RHO * D * U) * ydot
    return F, U


def multi_freq_fixture(
    seed: int,
    *,
    Cm: float = 1.2,
    Cv: float = 0.8,
    noise: float = 0.0,
    noise_kind: str = "white",
) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y0 = 0.05 * np.sin(2 * np.pi * 3 * t) + 0.03 * np.sin(2 * np.pi * 7 * t)
    # Force from clean motion; noise only on observed displacement (EIV).
    F, U = _force(y0, Cm, Cv)
    y = _add_noise(y0, seed, noise, noise_kind)
    return {
        "y": y,
        "F": F,
        "ht": DT,
        "U": U,
        "Cm_true": Cm,
        "Cv_true": Cv,
        "kind": "multi_freq",
    }


def single_freq_fixture(seed: int, *, Cm: float = 1.2, Cv: float = 0.8, with_mk: bool = False) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y = 0.05 * np.sin(2 * np.pi * 5 * t)
    F, U = _force(y, Cm, Cv)
    out = {"y": y, "F": F, "ht": DT, "U": U, "Cm_true": Cm, "Cv_true": Cv, "kind": "single_freq"}
    if with_mk:
        out["m"] = 1.0
        out["k"] = 100.0
    return out


def low_motion_fixture(seed: int) -> Dict[str, Any]:
    y = np.full(NT, 1e-12 * (seed % 17))
    return {"y": y, "F": np.zeros(NT), "ht": DT, "U": 1.0, "kind": "low_motion"}


def stokes_wang_fixture(seed: int, *, KC: float = 0.1, beta: float = 100.0, noise: float = 0.0) -> Dict[str, Any]:
    sw = stokes_wang_coefficients(KC=KC, beta=beta)
    assert sw["status"] == "ok"
    st = multi_freq_fixture(seed, Cm=float(sw["C_m"]), Cv=float(sw["C_v"]), noise=noise)
    st["kind"] = "stokes_wang"
    st["sw"] = sw
    return st


def _run(state: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
    spec_kw = {
        "y": state["y"],
        "F_fluid": state["F"],
        "rho": RHO,
        "D": D,
        "U": state.get("U"),
        "dt": state["ht"],
    }
    if "m" in state:
        spec_kw["m"] = state["m"]
    if "k" in state:
        spec_kw["k"] = state["k"]
    spec_kw.update(kw)
    eng = ResidualEngine(laws=[], oscillator_specs=[OscillatorSpec(**spec_kw)])
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _in_interval(true: float, est: float, half: float) -> bool:
    if not np.isfinite(est) or not np.isfinite(half):
        return False
    return abs(true - est) <= half


def coverage_trials(seeds: List[int]) -> Dict[str, Any]:
    hits_m, hits_v, errs = [], [], []
    for seed in seeds:
        for sigma in SIGMAS:
            for kind in NOISE_KINDS:
                st = multi_freq_fixture(seed, noise=sigma, noise_kind=kind)
                row = _run(st)["oscillator_reports"][0]
                if not row.get("identifiable"):
                    continue
                hits_m.append(_in_interval(st["Cm_true"], row["C_m"], row["error_half_width_Cm"]))
                hits_v.append(_in_interval(st["Cv_true"], row["C_v"], row["error_half_width_Cv"]))
                errs.append(abs(row["C_m"] - st["Cm_true"]) / max(abs(st["Cm_true"]), 1e-30))
                errs.append(abs(row["C_v"] - st["Cv_true"]) / max(abs(st["Cv_true"]), 1e-30))
    n = len(hits_m)
    cov_m = float(np.mean(hits_m)) if n else 0.0
    cov_v = float(np.mean(hits_v)) if n else 0.0
    p, z = 0.90, 2.0
    band = p - z * np.sqrt(p * (1 - p) / max(n, 1))
    return {
        "n": n,
        "coverage_Cm": cov_m,
        "coverage_Cv": cov_v,
        "coverage_min": min(cov_m, cov_v),
        "band": float(band),
        "median_rel_err": float(np.median(errs)) if errs else float("nan"),
        "pass_S3A": min(cov_m, cov_v) >= band and n > 0,
        "pass_S3B": (float(np.median(errs)) <= 0.10) if errs else False,
    }


def ni_rate(seeds: List[int]) -> Dict[str, Any]:
    ok = 0
    total = 0
    for seed in seeds:
        for builder in (low_motion_fixture, lambda s: single_freq_fixture(s, with_mk=False)):
            row = _run(builder(seed))["oscillator_reports"][0]
            total += 1
            ok += int(row.get("verdict") == "not_identifiable")
    rate = ok / max(total, 1)
    return {"rate": rate, "n": total, "pass_S3C": rate >= 0.95}


def sw_interval_pass(seeds: List[int]) -> Dict[str, Any]:
    fails = 0
    details = []
    for seed in seeds:
        st = stokes_wang_fixture(seed, noise=0.0)
        row = _run(st)["oscillator_reports"][0]
        sw = st["sw"]
        ok_m = _in_interval(sw["C_m"], row["C_m"], row["error_half_width_Cm"])
        ok_v = _in_interval(sw["C_v"], row["C_v"], row["error_half_width_Cv"])
        if not (row.get("identifiable") and ok_m and ok_v):
            fails += 1
        details.append({"seed": seed, "ok_m": ok_m, "ok_v": ok_v, "identifiable": row.get("identifiable")})
    return {"fails": fails, "n": len(seeds), "pass_S3D": fails == 0, "details": details[:3]}


def test_s3c_ni_cases():
    assert _run(low_motion_fixture(2841))["oscillator_reports"][0]["verdict"] == "not_identifiable"
    assert _run(single_freq_fixture(2841))["oscillator_reports"][0]["verdict"] == "not_identifiable"
    # known m,k unlocks single-freq path (may still EIV-gate on SNR)
    row = _run(single_freq_fixture(2841, with_mk=True))["oscillator_reports"][0]
    assert row["known_m_k"] is True


def test_s3_multifreq_accuracy():
    errs = []
    for seed in SEEDS_P[:10]:
        st = multi_freq_fixture(seed, noise=1e-4)
        row = _run(st)["oscillator_reports"][0]
        assert row["identifiable"]
        errs.append(abs(row["C_m"] - st["Cm_true"]) / st["Cm_true"])
        errs.append(abs(row["C_v"] - st["Cv_true"]) / st["Cv_true"])
    assert float(np.median(errs)) <= 0.10


def test_s3d_stokes_wang_interval():
    sw = stokes_wang_coefficients(KC=0.1, beta=100.0)
    assert sw["status"] == "ok"
    st = stokes_wang_fixture(2841)
    row = _run(st)["oscillator_reports"][0]
    assert row["identifiable"]
    assert _in_interval(sw["C_m"], row["C_m"], row["error_half_width_Cm"])
    assert _in_interval(sw["C_v"], row["C_v"], row["error_half_width_Cv"])
    assert stokes_wang_coefficients(KC=1.0, beta=100.0)["status"] == "outside_validity_range"
