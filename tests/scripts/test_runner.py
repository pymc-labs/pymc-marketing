#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Tests for the notebook runner script."""

import json
import re
import shlex
import sys
from pathlib import Path

import impulso.samplers
import pymc as pm
import pytest

# Add scripts to path for import
sys.path.insert(
    0, str(Path(__file__).parent.parent.parent / "scripts" / "run_notebooks")
)

from ci_changes import classify, write_outputs
from runner import (
    BLACKLIST,
    DOC_SOURCE,
    INJECTED_CODE,
    NOTEBOOKS_PATH,
    cell_durations,
    clear_cell_outputs,
    discover_notebooks,
    filter_blacklist,
    filter_dev_notebooks,
    mock_run,
    parse_args,
    run_parameters,
    select_notebooks,
)

ROOT = Path(__file__).parent.parent.parent
CI_MATRIX_FILE = ROOT / "scripts" / "run_notebooks" / "ci_matrix.json"


def _ci_splits() -> list[list[str]]:
    """Parse the notebook matrix used by the CI workflow."""
    with CI_MATRIX_FILE.open() as f:
        matrix = json.load(f)
    return [shlex.split(entry["split"]) for entry in matrix["include"]]


class TestFilterBlacklist:
    """Tests for the filter_blacklist function."""

    def test_filters_blacklisted_notebook(self):
        """Test that blacklisted notebooks are filtered out."""
        notebooks = [Path("docs/source/notebooks/mmm/mmm_chronos.ipynb")]
        result = filter_blacklist(notebooks)
        assert result == []

    def test_keeps_non_blacklisted_notebook(self):
        """Test that non-blacklisted notebooks are kept."""
        notebooks = [Path("docs/source/notebooks/mmm/mmm_example.ipynb")]
        result = filter_blacklist(notebooks)
        assert result == notebooks

    def test_mixed_list(self):
        """Test filtering a list with both blacklisted and non-blacklisted notebooks."""
        notebooks = [
            Path("docs/source/notebooks/mmm/mmm_chronos.ipynb"),
            Path("docs/source/notebooks/mmm/mmm_example.ipynb"),
        ]
        result = filter_blacklist(notebooks)
        assert result == [Path("docs/source/notebooks/mmm/mmm_example.ipynb")]

    def test_empty_list(self):
        """Test filtering an empty list."""
        result = filter_blacklist([])
        assert result == []

    def test_blacklist_contains_chronos(self):
        """Test that the BLACKLIST contains the expected notebook."""
        assert "docs/source/notebooks/mmm/mmm_chronos.ipynb" in BLACKLIST


class TestFilterDevNotebooks:
    """Tests for the filter_dev_notebooks function."""

    def test_removes_dev_notebooks(self):
        """Test that dev drafts are filtered out."""
        notebooks = [
            Path("docs/source/notebooks/clv/dev/gamma_gamma_dev.ipynb"),
            Path("docs/source/notebooks/clv/clv_quickstart.ipynb"),
        ]
        result = filter_dev_notebooks(notebooks)
        assert result == [Path("docs/source/notebooks/clv/clv_quickstart.ipynb")]

    def test_keeps_guide_notebooks(self):
        """Test that guide notebooks are not mistaken for dev drafts."""
        notebooks = [Path("docs/source/guide/mmm/mmm_learning_path.ipynb")]
        assert filter_dev_notebooks(notebooks) == notebooks


class TestDiscoverNotebooks:
    """Tests for the discover_notebooks function."""

    def test_includes_every_notebook_outside_dev(self):
        """Test discovery reaches every on-disk notebook outside dev/."""
        on_disk = {
            nb for nb in NOTEBOOKS_PATH.rglob("*.ipynb") if "dev" not in nb.parts[:-1]
        }
        missing = on_disk - set(discover_notebooks())
        assert not missing, f"Undiscovered notebooks: {sorted(missing)}"

    def test_includes_every_guide_notebook(self):
        """Test discovery covers all notebooks under docs/source/guide."""
        on_disk = set((DOC_SOURCE / "guide").rglob("*.ipynb"))
        missing = on_disk - set(discover_notebooks())
        assert not missing, f"Undiscovered guide notebooks: {sorted(missing)}"

    def test_excludes_dev_notebooks(self):
        """Test that dev drafts are not part of the website universe."""
        discovered = set(discover_notebooks())
        dev = {nb for nb in NOTEBOOKS_PATH.rglob("*.ipynb") if "dev" in nb.parts[:-1]}
        assert dev, "Expected dev drafts on disk for this test"
        assert not (discovered & dev)


class TestSelectNotebooks:
    """Tests for the select_notebooks function."""

    def test_default_selects_all_website_notebooks(self):
        """Test the default selection is all non-blacklisted notebooks."""
        assert select_notebooks() == filter_blacklist(discover_notebooks())

    def test_single_notebook(self):
        """Test resolving a single notebook relative to the notebooks dir."""
        result = select_notebooks(notebooks=["mmm/mmm_example.ipynb"])
        assert result == [NOTEBOOKS_PATH / "mmm" / "mmm_example.ipynb"]

    def test_slice(self):
        """Test index slicing matches the sorted full list."""
        all_notebooks = select_notebooks()
        result = select_notebooks(start_idx=2, end_idx=5)
        assert result == all_notebooks[2:5]

    def test_exclude_dirs(self):
        """Test directory exclusion keeps guide notebooks."""
        result = select_notebooks(
            exclude_dirs=["mmm", "clv", "bass", "customer_choice", "general"]
        )
        assert all(nb.parent != NOTEBOOKS_PATH / "mmm" for nb in result)
        assert Path("docs/source/guide/mmm/mmm_learning_path.ipynb") in set(result)


class TestWebsiteCoverage:
    """The union of the CI matrix splits covers every website notebook."""

    def test_union_of_ci_splits_covers_all_website_notebooks(self):
        """Test every website notebook is run by exactly the union of splits."""
        covered: set[Path] = set()
        for tokens in _ci_splits():
            args = parse_args(tokens)
            covered.update(
                select_notebooks(
                    notebooks=args.notebooks,
                    exclude_dirs=args.exclude_dirs,
                    start_idx=args.start_idx,
                    end_idx=args.end_idx,
                )
            )
        expected = set(filter_blacklist(discover_notebooks()))
        missing = expected - covered
        extra = covered - expected
        assert not missing, (
            f"Website notebooks not covered by any CI split: {sorted(missing)}"
        )
        assert not extra, (
            f"Notebooks run by CI splits but not on the website: {sorted(extra)}"
        )


class TestClassifyChanges:
    """The classifier that picks the notebook CI matrix mode."""

    @pytest.mark.parametrize(
        ("event", "changed", "runnable", "expected"),
        [
            pytest.param("push", [], [], "full", id="push"),
            pytest.param(
                "pull_request",
                ["pymc_marketing/x.py"],
                ["pymc_marketing/x.py"],
                "full",
                id="package-code",
            ),
            pytest.param(
                "pull_request",
                [".github/workflows/test_notebook.yml"],
                [".github/workflows/test_notebook.yml"],
                "full",
                id="workflow-edit",
            ),
            pytest.param(
                "pull_request",
                ["data/some_dataset.csv"],
                ["data/some_dataset.csv"],
                "full",
                id="data-file",
            ),
            pytest.param(
                "pull_request",
                ["docs/source/notebooks/mmm/mmm_example.ipynb"],
                ["docs/source/notebooks/mmm/mmm_example.ipynb"],
                "selective",
                id="one-notebook",
            ),
            pytest.param(
                "pull_request",
                ["docs/source/notebooks/mmm/mmm_example.ipynb"],
                [],
                "skip",
                id="delete-only",
            ),
        ],
    )
    def test_mode(self, event, changed, runnable, expected):
        """Test the mode picked for a triggering event and changed files."""
        mode, _ = classify(event, changed, runnable)
        assert mode == expected

    def test_selective_matrix_runs_the_changed_notebook(self):
        """Test the selective matrix names the changed notebook."""
        _, matrix = classify(
            "pull_request",
            ["docs/source/notebooks/mmm/mmm_example.ipynb"],
            ["docs/source/notebooks/mmm/mmm_example.ipynb"],
        )
        parsed = json.loads(matrix)
        assert parsed["include"][0]["split"] == (
            "--notebooks docs/source/notebooks/mmm/mmm_example.ipynb"
        )

    def test_full_matrix_is_a_single_line(self):
        """Test the full matrix is one line, as every output line must be."""
        _, matrix = classify("push", [], [])
        assert matrix == json.dumps(json.loads(matrix))

    def test_write_outputs_lines_are_key_value(self, tmp_path, monkeypatch):
        """Test the job outputs are single key=value lines."""
        output = tmp_path / "github_output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))

        write_outputs("selective", '{"include": []}')

        lines = output.read_text().splitlines()
        assert lines == ["mode=selective", 'matrix={"include": []}']
        assert all(re.fullmatch(r"\w+=.*", line) for line in lines)


class TestClearCellOutputs:
    """Tests for the clear_cell_outputs function."""

    def test_clears_code_cell_outputs(self):
        """Test that code cell outputs are cleared."""
        cells = [
            {"cell_type": "code", "outputs": ["some output"], "execution_count": 1}
        ]
        clear_cell_outputs(cells)
        assert cells[0]["outputs"] == []
        assert cells[0]["execution_count"] is None

    def test_ignores_markdown_cells(self):
        """Test that markdown cells are not affected."""
        cells = [{"cell_type": "markdown", "source": "# Title"}]
        clear_cell_outputs(cells)
        assert "outputs" not in cells[0]

    def test_clears_multiple_code_cells(self):
        """Test clearing outputs from multiple code cells."""
        cells = [
            {"cell_type": "code", "outputs": ["output1"], "execution_count": 1},
            {"cell_type": "markdown", "source": "# Title"},
            {"cell_type": "code", "outputs": ["output2"], "execution_count": 2},
        ]
        clear_cell_outputs(cells)
        assert cells[0]["outputs"] == []
        assert cells[0]["execution_count"] is None
        assert "outputs" not in cells[1]
        assert cells[2]["outputs"] == []
        assert cells[2]["execution_count"] is None


class TestRunParameters:
    """Tests for the run_parameters function."""

    def test_creates_run_params(self):
        """Test that run_parameters creates correct RunParams for each notebook."""
        notebooks = [Path("notebook1.ipynb"), Path("notebook2.ipynb")]
        result = run_parameters(notebooks)
        assert len(result) == 2
        assert result[0]["notebook_path"] == Path("notebook1.ipynb")
        assert result[0]["mock"] is True
        assert result[1]["notebook_path"] == Path("notebook2.ipynb")
        assert result[1]["mock"] is True

    def test_empty_list(self):
        """Test run_parameters with an empty list."""
        result = run_parameters([])
        assert result == []


class TestCellDurations:
    """Tests for harvesting nbclient per-cell timing metadata."""

    @staticmethod
    def _cells(cells_metadata):
        from types import SimpleNamespace

        return [SimpleNamespace(metadata=m) for m in cells_metadata]

    def test_busy_to_idle_span(self):
        cells = self._cells(
            [
                {
                    "execution": {
                        "iopub.status.busy": "2026-01-01T00:00:00.000000Z",
                        "iopub.status.idle": "2026-01-01T00:00:02.500000Z",
                    }
                }
            ]
        )
        assert cell_durations(cells) == [{"cell": 0, "seconds": 2.5}]

    def test_skips_cells_without_timestamps(self):
        cells = self._cells(
            [
                {},
                {"execution": {"iopub.status.busy": "2026-01-01T00:00:00.000000Z"}},
                {
                    "execution": {
                        "iopub.status.busy": "2026-01-01T00:00:01.000000Z",
                        "iopub.status.idle": "2026-01-01T00:00:01.250000Z",
                    }
                },
            ]
        )
        assert cell_durations(cells) == [{"cell": 2, "seconds": 0.25}]


class TestMockRun:
    """Tests that execute a real tiny notebook through mock_run."""

    def test_cell_indexes_match_the_file(self, tmp_path):
        """Reported cell indexes are positions in the notebook file.

        The injected mock cell (and its import time) must not shift the
        numbering: for a [markdown, code] file only the code cell runs and
        it must be reported as cell#1, not cell#2 or cell#0.
        """
        import nbformat

        nb = nbformat.v4.new_notebook()
        nb.cells = [
            nbformat.v4.new_markdown_cell("# Title"),
            nbformat.v4.new_code_cell("x = 1"),
        ]
        path = tmp_path / "tiny.ipynb"
        nbformat.write(nb, path)

        durations = mock_run(path)

        assert len(durations) == 1
        assert durations[0]["cell"] == 1
        assert durations[0]["seconds"] > 0


class TestInjectedCode:
    """Tests for the mocks injected at the top of each notebook."""

    def test_caps_posterior_and_prior_draws(self, monkeypatch):
        """Test the mock posterior keeps its own cap, above the prior predictive cap."""
        # Register the originals so monkeypatch restores what the injected code patches
        for name in ("sample", "sample_prior_predictive", "HalfFlat", "Flat"):
            monkeypatch.setattr(pm, name, getattr(pm, name))
        monkeypatch.setattr(
            impulso.samplers,
            "_raise_on_incomplete_draws",
            impulso.samplers._raise_on_incomplete_draws,
        )
        injected: dict = {}
        exec(INJECTED_CODE, injected)  # noqa: S102 -- runs it as the injected cell does

        with pm.Model():
            pm.Normal("x")
            idata = pm.sample(draws=2_000, chains=2)
            prior = pm.sample_prior_predictive(draws=2_000)

        posterior_draws = injected["MAX_POSTERIOR_DRAWS"]
        assert dict(idata["posterior"].sizes) == {"chain": 2, "draw": posterior_draws}
        assert prior["prior"].sizes["draw"] == injected["MAX_PRIOR_DRAWS"]
        assert posterior_draws > injected["MAX_PRIOR_DRAWS"]
