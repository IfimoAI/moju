# Schema 2.2 results layers and report card

Moju 2.10.0 adds an additive **schema 2.2** results architecture: layer panels,
optional profiles, and a one-page report card. Default overall scoring is
unchanged when you omit a profile (core profile = prior behaviour).

Gate: [`docs/design/2.10.0-item4-results.md`](../design/2.10.0-item4-results.md)
(provenance re-run on committed code; packs A/B).

## Profiles

```python
from moju.monitor import ResidualEngine, evaluate

eng = ResidualEngine(laws=[...], constants={...}, profile="credibility")
reports = evaluate(eng, [state])
report = reports[0]
assert report["schema_version"].startswith("2.2")
```

Profile ids include `core`, `consistency`, `credibility`, `fsi`, and `full`.
Credibility summary flips to `issues_found` when any required check is **Flag**.

## Report card

```python
from pathlib import Path
from moju.monitor.report_card import write_report_card

write_report_card(report, Path("card.html"), fmt="html")
write_report_card(report, Path("card.md"), fmt="md")
```

The card shows the headline admissibility score, profile stamp, schema version,
and checks grouped by layer.
