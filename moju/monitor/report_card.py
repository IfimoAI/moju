"""One-page report card (HTML / Markdown) for schema 2.2 audit reports."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping, Union


def _headline(report: Mapping[str, Any]) -> str:
    score = report.get("overall_admissibility_score")
    level = report.get("overall_admissibility_level") or ""
    try:
        score_s = f"{float(score):.4f}"
    except (TypeError, ValueError):
        score_s = "n/a"
    return f"Overall admissibility {score_s} ({level})"


def write_report_card(
    report: Mapping[str, Any],
    path: Union[str, Path],
    fmt: str = "html",
) -> Path:
    """
    Write a one-page report card with headline scores and a layer/check panel.

    ``fmt`` is ``\"html\"`` or ``\"md\"``.
    """
    path = Path(path)
    fmt_l = str(fmt).lower().strip()
    if fmt_l not in ("html", "md", "markdown"):
        raise ValueError("fmt must be 'html' or 'md'")
    if fmt_l == "markdown":
        fmt_l = "md"

    headline = _headline(report)
    profile = report.get("profile_version") or report.get("profile") or "core"
    cred = report.get("credibility_summary")
    checks = list(report.get("checks") or [])
    layers = report.get("layers") or {}

    if fmt_l == "md":
        lines = [
            f"# Moju report card",
            "",
            f"**{headline}**",
            "",
            f"- Profile: `{profile}`",
            f"- Schema: `{report.get('schema_version')}`",
        ]
        if cred is not None:
            lines.append(f"- Credibility summary: `{cred}`")
        lines.extend(["", "## Checks by layer", ""])
        for layer_id in (
            "physics_admissibility",
            "physics_consistency",
            "numerical_credibility",
            "reference_comparisons",
        ):
            meta = layers.get(layer_id) or {}
            lines.append(f"### {layer_id} (n={meta.get('n_checks', 0)})")
            layer_checks = [c for c in checks if c.get("layer") == layer_id]
            if not layer_checks:
                lines.append("- _(none)_")
            else:
                for c in layer_checks[:50]:
                    verd = c.get("verdict") or c.get("status")
                    lines.append(
                        f"- `{c.get('family')}/{c.get('name')}`: {verd}"
                        + (f" ({c.get('reason')})" if c.get("reason") else "")
                    )
            lines.append("")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # HTML
    rows = []
    for c in checks[:200]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(c.get('layer')))}</td>"
            f"<td>{html.escape(str(c.get('family')))}</td>"
            f"<td>{html.escape(str(c.get('name')))}</td>"
            f"<td>{html.escape(str(c.get('status')))}</td>"
            f"<td>{html.escape(str(c.get('verdict') or ''))}</td>"
            "</tr>"
        )
    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Moju report card</title>
<style>
body {{ font-family: Georgia, serif; margin: 2rem; color: #1a1a1a; }}
h1 {{ font-size: 1.6rem; }}
.meta {{ color: #444; margin-bottom: 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.4rem 0.6rem; font-size: 0.92rem; }}
th {{ background: #f4f4f0; }}
</style></head><body>
<h1>{html.escape(headline)}</h1>
<div class="meta">
Profile: <strong>{html.escape(str(profile))}</strong>
&nbsp;|&nbsp; Schema: {html.escape(str(report.get('schema_version')))}
{('&nbsp;|&nbsp; Credibility: <strong>' + html.escape(str(cred)) + '</strong>') if cred is not None else ''}
</div>
<h2>Check panel</h2>
<table>
<thead><tr><th>Layer</th><th>Family</th><th>Name</th><th>Status</th><th>Verdict</th></tr></thead>
<tbody>
{''.join(rows) if rows else '<tr><td colspan="5">(no checks)</td></tr>'}
</tbody></table>
</body></html>
"""
    path.write_text(body, encoding="utf-8")
    return path


__all__ = ["write_report_card"]
