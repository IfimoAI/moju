"""HTML audit report + model-card Markdown (`moju[report]`)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def write_model_card_snippet(report: Mapping[str, Any]) -> str:
    """Markdown model-card snippet from an audit report dict."""
    ver = report.get("moju_version", "unknown")
    level = report.get("overall_admissibility_level", "n/a")
    score = report.get("overall_admissibility_score", float("nan"))
    lines = [
        f"# Moju model card",
        "",
        f"- **moju** version: `{ver}`",
        f"- Overall admissibility: **{level}** (score={score})",
    ]
    cg = report.get("coarse_grid_warning")
    if isinstance(cg, dict):
        lines.append(
            f"- Coarse-grid warning: {'triggered' if cg.get('triggered') else 'not triggered'}"
        )
    # Implied ±Y if present in closure-ish fields or per_key notes
    id_map = report.get("implied_identifiability") or {}
    if id_map:
        lines.append("- Implied-parameter identifiability:")
        for bn, meta in list(id_map.items())[:8]:
            if isinstance(meta, dict):
                lines.append(f"  - `{bn}`: {meta.get('status', 'n/a')}")
    # Look for error half-width summary if caller attached it
    if report.get("implied_error_half_width_median") is not None:
        y = report["implied_error_half_width_median"]
        name = report.get("implied_parameter_name", "implied parameter")
        lines.append(f"- `{name}` ± error (median half-width): {y}")
    elif report.get("error_half_width_median") is not None:
        lines.append(
            f"- implied parameter ± {report['error_half_width_median']} (median half-width)"
        )
    else:
        # Ensure ± appears when estimates were used and Y is in nested structure
        for key, val in (report.get("per_key") or {}).items():
            if isinstance(val, dict) and val.get("error_half_width_median") is not None:
                lines.append(
                    f"- `{key}` ± {val['error_half_width_median']} (median half-width)"
                )
                break
    lines.append("")
    return "\n".join(lines)


def write_audit_html(
    report: Mapping[str, Any],
    path: str | Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """
    Write a self-contained HTML report with a matplotlib figure built only from
    the audit result dict (no re-inference).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "write_audit_html requires matplotlib. Install with: pip install 'moju[report]'"
        ) from err

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    per_key = report.get("per_key") or {}
    names = []
    scores = []
    for k, v in per_key.items():
        if isinstance(v, dict) and v.get("admissibility_score") is not None:
            try:
                scores.append(float(v["admissibility_score"]))
                names.append(str(k))
            except (TypeError, ValueError):
                continue
    fig, ax = plt.subplots(figsize=(8, 4))
    if scores:
        ax.barh(range(len(scores)), scores, color="#2c5f6e")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Admissibility score")
        ax.set_ylabel("Residual key")
    else:
        ax.text(0.5, 0.5, "No per-key scores", ha="center", va="center")
        ax.set_xlabel("Admissibility score")
        ax.set_ylabel("Residual key")
    ax.set_title(title or "Moju per-key admissibility")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    ver = report.get("moju_version", "")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Moju audit report</title></head>
<body>
<h1>Moju audit report</h1>
<p>Moju version: {ver}</p>
<p>Overall: {report.get('overall_admissibility_level')}
 (score={report.get('overall_admissibility_score')})</p>
<img alt="per-key admissibility" src="data:image/png;base64,{b64}"/>
</body></html>
"""
    out.write_text(html)
    return out
