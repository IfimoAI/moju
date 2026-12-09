# Agent interface: JSON audit, CLI, and optional MCP

Moju 2.7.0 adds an agent-facing surface on top of the existing library API.
**Defaults are unchanged:** importing and calling `audit` behaves as in 2.6.0.
Report schema version is **2.1** (additive optional fields).

**Release status:** go/no-go **SHIP** — see
[`docs/design/2.7.0-item4-results.md`](../design/2.7.0-item4-results.md).

## JSON schema

```python
from moju.monitor import audit, report_json_schema

report = audit(engine.log, last_residual_dict=residuals)
schema = report_json_schema()  # draft 2020-12, schema_version const "2.1"
```

Optional 2.1 fields (present when the corresponding features are used):
`violation_locations`, `failure_types`, `verdicts`, `conformal_scale`,
`error_half_width_median` / `implied_error_half_width_median`.

## CLI

Ships with the package (no new core dependencies):

```bash
moju audit path/to/config.json --json
```

Minimal config:

```json
{
  "state": "/abs/path/to/state.npz",
  "laws": [{"name": "fourier_conduction"}],
  "constants": {"alpha": 0.01},
  "weighted_norms": false
}
```

`state` must be a `.npz` or `.json` file path. Without `--json`, a short human summary is printed.

## Optional MCP server

```bash
pip install 'moju[mcp]'
moju-mcp
```

Tools are **read-only**, accept **explicit file paths only**, make **no network calls**
from audit handlers, and do not execute arbitrary code beyond Moju’s audit stack.
`import moju` never imports the MCP SDK.

## Limitations

- The CLI does not train models or download data.
- Schema 2.1 is additive; older clients that ignore unknown fields keep working.
- MCP is optional; environments without `mcp` still get the CLI and schema.
