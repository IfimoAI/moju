# Moju paper — canonical links

Use these URLs in README badges, citations, and Colab notebook headers.

| Field | Value |
|-------|--------|
| **Zenodo record (PDF preprint)** | https://zenodo.org/records/20519331 |
| **DOI** | [10.5281/zenodo.20519331](https://doi.org/10.5281/zenodo.20519331) |
| **GitHub (software + notebooks)** | https://github.com/IfimoAI/moju |
| **PyPI** | `pip install moju` |
| **Colab — Path A (paper reproduction)** | https://colab.research.google.com/github/IfimoAI/moju/blob/main/examples/Notebooks/moju_slab_cooling_paper.ipynb |
| **Colab — Path B (instant audit)** | https://colab.research.google.com/github/IfimoAI/moju/blob/main/examples/Notebooks/media/moju_slab_cooling_path_b.ipynb |

## What lives where

| Artifact | Location |
|----------|----------|
| **Manuscript (PDF)** | Zenodo — cite the DOI or record URL |
| **Moju library** | GitHub + PyPI |
| **Reproduction & demos** | GitHub notebooks and Open in Colab links above |

The preprint PDF is on Zenodo; software and Colab notebooks are on GitHub. Zenodo does **not** host LaTeX source, BibTeX bundles, or figure-build scripts.

## DOI badge (Markdown)

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20519331.svg)](https://doi.org/10.5281/zenodo.20519331)
```

## Path A / Path B pinned environment

Reproduce the Zenodo slab-cooling notebooks with **Python 3.11.14** and:

| Package | Version |
|---------|---------|
| `jax` | 0.9.1 |
| `jaxlib` | 0.9.1 |
| `optax` | 0.2.7 |
| `numpy` | 2.4.3 |

Pins live in [`examples/Notebooks/requirements-paper.txt`](../examples/Notebooks/requirements-paper.txt) and in the notebooks' install cells. They match the `physics_ai` conda env that ran the seven playground `moju_1D_Heat_Simulation_lbfgs_*.ipynb` trainings (kernelspec `physics_ai`, `language_info` 3.11.14) before the 2026-05-30 reference commit. Path A also seeds `random` / NumPy (`0`) and uses `jax.random.PRNGKey(0)`. Scoring code, expected scores (e.g. 93.42%), and the 0.5 pp tolerance are unchanged. See issue #49.

## Maintainer notes

- Push notebook renames to GitHub **`main`** before sharing Colab badge links.
- Do not commit Zenodo preview URLs with `?token=...`.
