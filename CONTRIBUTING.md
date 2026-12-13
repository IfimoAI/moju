# Contributing to Moju

Thank you for your interest in Moju. Bug reports, documentation fixes, new examples, and code changes are welcome through [GitHub issues](https://github.com/IfimoAI/moju/issues) and pull requests.

## License of contributions

Moju is released under the [MIT License](LICENSE). By submitting a contribution, you agree that it is licensed under the same MIT License.

## Developer Certificate of Origin (DCO)

Every commit in a pull request must carry a `Signed-off-by` line. The sign-off certifies that you wrote the change or otherwise have the right to submit it under the project's license, as described in the [Developer Certificate of Origin 1.1](https://developercertificate.org/).

Add the sign-off with `-s`:

```bash
git commit -s -m "Fix Path B spacing check for 2D grids"
```

This appends a line using your configured `user.name` and `user.email`:

```text
Signed-off-by: Your Name <you@example.com>
```

To sign off commits you already made on your branch:

```bash
git rebase --signoff main
```

If you use AI coding tools, you remain responsible for reviewing the change and for the sign-off.

## Development setup

```bash
git clone https://github.com/IfimoAI/moju.git
cd moju
pip install -e ".[dev]"        # add ,torch or ,io for those extras
pytest
```

## Pull requests

- Keep each pull request focused on one change.
- Add or update tests under `tests/` for behavior changes.
- Update `README.md`, `docs/`, and the `Unreleased` section of `CHANGELOG.md` when user-facing behavior changes.
- See [`VERSIONING.md`](VERSIONING.md) for the versioning policy.
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## How to add a new governing law

Moju can register a named residual so a monitor spec may use `{"name": "…"}`
like a built-in `Laws.*` entry. The worked example is
[`examples/cookbook_register_law_heat_1d.py`](examples/cookbook_register_law_heat_1d.py).

### Steps

1. Implement a residual callable whose positional parameters are the field /
   coefficient names you will map from state (e.g. `T_t`, `T_xx`, `alpha`).
2. Register it with `moju.registry.register_law`:

   ```python
   from moju.registry import register_law, unregister_law

   register_law(
       "heat_1d",
       heat_1d,
       required_keys=("T_t", "T_xx", "alpha"),
       scale_recipe=optional_scale_fn,   # term-balance scale_k helper
       time_scale="fourier",             # optional dimensional time-scale tag
       overwrite=True,                   # only for local experiments
   )
   ```

3. Drive it through `ResidualEngine` with `laws=[{"name": "heat_1d"}]` (optional
   explicit `state_map` if keys differ from `required_keys`).
4. Prefer packaging third-party laws via the `moju.laws` entry-point group so
   they load without editing Moju itself (see README “Registering custom laws”).
5. Call `unregister_law` in tests / examples when finished so process-global
   state does not leak.

### Tests a new law must pass

Add or extend tests under `tests/` so that:

- **Registration round-trip:** `register_law` → resolve by name →
  `unregister_law` leaves no residual entry for that name.
- **Consistent state:** on an analytic or manufactured solution that satisfies
  the residual, `audit` yields a high law score (near 1) for that key.
- **Inconsistent state:** a deliberate residual injection lowers the score /
  tier as expected.
- **Law source provenance:** the audit report records `law_sources[name]` with
  `source` in `{registered, entry_point}` as appropriate.
- **Hooks (if used):** any `scale_recipe`, `time_scale`, or `implied_check` is
  covered by a unit test (see `tests/test_custom_law_hooks.py` and related
  registry tests).

Keep defaults unchanged for users who never register the law.
