# Notebook Runner

Provides tools for executing Jupyter notebooks in the `docs/source/notebooks/`
directory in two modes:

| Mode | Purpose | Backend |
|---|---|---|
| **Smoke-test** | Fast CI check for runtime errors | `nbclient` + mocked PyMC sampling |
| **Real execution** | Full run-through with actual sampling | `jupyter execute` |

The `.nc` files under `docs/source/notebooks/` are stored with Git LFS. Run
`git lfs pull` before running the MMM notebooks, otherwise the notebooks that
load `mmm/multidimensional_model.nc` fail on the LFS pointer file.

---

## Smoke-test (fast, mock mode)

Runs notebooks with `pm.sample` replaced by a fast mock. Use for CI or quick
local checks.

The mock returns at most `MAX_POSTERIOR_DRAWS` (250) draws per chain and `pm.sample_prior_predictive` at most `MAX_PRIOR_DRAWS` (50), whatever the notebook asks for, so the CI runners do not run out of memory (#3582).
Notebook code must therefore read draw counts from the data (`idata.posterior.sizes["draw"]`) instead of the sampler settings.
See `injected.py`.

### All notebooks

```bash
# Directly
python scripts/run_notebooks/runner.py

# Makefile commands
make run_notebooks        # all notebooks
make run_notebooks_mmm    # MMM only
make run_notebooks_other  # non-MMM only
```

### Specific notebook(s)

Pass relative paths from the repo root:

```bash
python scripts/run_notebooks/runner.py \
    --notebooks docs/source/notebooks/bass/bass_example.ipynb
```

### Directory / index range

```bash
# Run all notebooks in a directory
python scripts/run_notebooks/runner.py --notebooks mmm

# Run a slice (3rd through 5th notebook in mmm/)
python scripts/run_notebooks/runner.py --notebooks mmm --start-idx 2 --end-idx 5

# Exclude directories
python scripts/run_notebooks/runner.py --exclude-dirs mmm clv

# Run with bounded parallelism (e.g. 4 kernels, as in CI)
python scripts/run_notebooks/runner.py --jobs 4

# Run with one kernel per core
python scripts/run_notebooks/runner.py --jobs -1

# Record per-notebook and per-cell durations as JSON
python scripts/run_notebooks/runner.py --jobs 4 --durations-file durations.json
```

### Listing a selection

Pass `--list` to print the notebooks a selection resolves to, one per line,
without running anything:

```bash
python scripts/run_notebooks/runner.py --notebooks mmm --end-idx 10 --list
```

### Coverage check

The CI matrix in `.github/workflows/test_notebook.yml` splits notebooks by
directory and index ranges, so the matrix alone does not guarantee that every
website notebook is run somewhere. A pytest check parses the matrix, unions
the splits, and compares the result against every notebook under
`docs/source/notebooks/` plus the guide notebooks, minus dev drafts (not
rendered on the website) and `BLACKLIST`:

```bash
uv run --extra test pytest tests/scripts/test_runner.py
```

The same check runs as the `coverage` job in the `Test Notebooks` workflow.
If it fails, either add a split covering the missing notebooks or fix the
selection of an existing split.

---

## Real execution (headless, full sampling)

Uses `jupyter execute` to run every cell for real with no mocking.
Useful for validating notebook output during migration or release.

### Single notebook

```bash
uv run jupyter execute docs/source/notebooks/mmm/mmm_example.ipynb
```

Save executed results (outputs including plots) back to the notebook:

```bash
uv run jupyter execute docs/source/notebooks/mmm/mmm_example.ipynb --inplace
```

### All notebooks in a directory

```bash
for nb in docs/source/notebooks/mmm/*.ipynb; do
    uv run jupyter execute "$nb" --inplace
done
```

### All MMM notebooks (alternative)

```bash
find docs/source/notebooks/mmm -name '*.ipynb' -exec uv run jupyter execute {} --inplace \;
```

### Clearing stale outputs

Before re-executing, clear any outputs that may contain stale or invalid
metadata:

```bash
uv run jupyter nbconvert --clear-output docs/source/notebooks/mmm/mmm_quickstart.ipynb
```

### Known pitfalls

- **`.ipynb_checkpoints`**: `jupyter execute` creates auto-save checkpoint
  files under `.ipynb_checkpoints/`. The gallery validation pre-commit hook
  (`gallery-in-sync`) scans the filesystem and will fail if it finds
  checkpoint files not listed in `gallery.yaml`. Clean them up before
  committing:

  ```bash
  find docs/source/notebooks -name .ipynb_checkpoints -type d -exec rm -rf {} +
  ```
