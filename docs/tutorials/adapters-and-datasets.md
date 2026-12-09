# Adapters and dataset loaders

Optional extras only — `import moju` does **not** pull adapter or dataset deps.

| Extra | Entry points |
|-------|----------------|
| `moju[torch]` | `moju.adapters.audit_torch_module` |
| `moju[neuraloperator]` | neural-operator adapter |
| `moju[physicsnemo]` | PhysicsNeMo adapter (install env-specific) |
| `moju[datasets]` | PDEBench / The Well helpers |

```python
from moju.adapters import audit_torch_module

report = audit_torch_module(
    module,  # torch.nn.Module returning fields or a dict of fields
    grid={"x": x, "t": t},
    laws=["burgers_equation"],
    constants={"nu": 0.01},
)
print(report["overall_admissibility_score"])
```

Missing dataset paths raise `FileNotFoundError`; present `.npz` bundles return
audit-compatible field dicts for Path B audits.
