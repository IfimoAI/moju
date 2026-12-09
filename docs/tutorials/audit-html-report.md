# HTML audit report and model-card snippet

Install: `pip install 'moju[report]'`.

```python
from moju.monitor import write_audit_html, write_model_card_snippet

write_audit_html(report, "out/audit.html", title="My surrogate")
print(write_model_card_snippet(report))
```

- Report schema version is **2.0** (additive optional fields for coarse-grid
  warning and implied metadata). Audits without estimates still validate.
- HTML embeds a matplotlib figure of per-key admissibility scores and the Moju
  version string.
- Model-card Markdown includes `moju`, overall level/score, and `±` half-width
  text when error estimates were attached to the report.
