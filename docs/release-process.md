# Moju release process

This document describes how to cut a Moju release and publish it to PyPI using
**Trusted Publishing** (OIDC). No API tokens are stored in GitHub secrets for
the automated path.

## Prerequisites (one-time)

1. On [PyPI](https://pypi.org/manage/account/publishing/) and
   [TestPyPI](https://test.pypi.org/manage/account/publishing/), add a Trusted
   Publisher for project `moju` pointing at this GitHub repository, workflow
   `.github/workflows/publish-pypi.yml`, and environments `pypi` / `testpypi`
   as appropriate.
2. In the GitHub repo, create environments named **`pypi`** and **`testpypi`**.
   Require reviewers on `pypi` (recommended for production).
3. After Trusted Publishing is confirmed working, **delete** the legacy
   repository secret `PYPI_API_TOKEN` so token-based uploads cannot run by
   accident.

## Production publish (tag → GitHub Release → approve → upload)

1. Ensure `main` has the intended release commit (version bump, CHANGELOG,
   regression ledger). Version in `pyproject.toml`, `moju/__init__.py`, and the
   `CITATION.cff` version line must match.
2. Create and push an annotated tag matching that version:

   ```bash
   git tag -a v2.10.1 -m "Moju 2.10.1"
   git push origin v2.10.1
   ```

3. Publish a **GitHub Release** for that tag (UI or `gh release create`).
   Publishing the release triggers `.github/workflows/publish-pypi.yml`.
4. The workflow **builds** from the release tag, runs `twine check`, verifies
   the tag matches `pyproject.toml`, and skips upload if that version is already
   on PyPI.
5. Approve the pending job in the GitHub **`pypi`** environment (if required
   reviewers are configured).
6. Upload uses `pypa/gh-action-pypi-publish` with OIDC and **provenance
   attestations** (default on `release/v1`). No `PYPI_API_TOKEN`.

## TestPyPI dry run

1. Push the same annotated tag (or an existing tag you intend to dry-run).
2. In Actions → **Publish to PyPI** → **Run workflow**, select the tag ref and
   set **target** to `testpypi`.
3. Approve the **`testpypi`** environment if required.
4. Install from TestPyPI to verify:

   ```bash
   pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ moju==VERSION
   ```

## Manual twine fallback

If Trusted Publishing is unavailable, you may build and upload locally (never
commit tokens):

```bash
python -m pip install -U build twine
rm -rf dist build *.egg-info
python -m build
python -m twine check dist/*
# twine upload --repository testpypi dist/moju-*
# twine upload dist/moju-*
```

Prefer restoring Trusted Publishing rather than keeping a long-lived API token
in CI.
