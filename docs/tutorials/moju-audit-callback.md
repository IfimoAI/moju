# Training callback (`MojuAuditCallback`)

Install: `pip install 'moju[train]'` (TensorBoard optional; W&B lazy-imported).

```python
from moju.train import MojuAuditCallback

cb = MojuAuditCallback(
    every_n_steps=50,
    laws=["burgers_equation"],
    constants={"nu": 0.01},
    engine_kwargs={"implied_error_estimates": True},
)
# call cb.on_batch_end(step, fields_dict) from your training loop
```

Each logged event includes `admissibility_score` and implied summaries. With
estimates enabled, a median `error_half_width` is attached when available.
Core `import moju` never imports `wandb` or `tensorboard`.
