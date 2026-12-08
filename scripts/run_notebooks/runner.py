"""Script to run all notebooks in the docs/source/notebooks directory.

Examples
--------
Run all the notebooks in the documentation:

```terminal
python scripts/run_notebooks/runner.py
```

Run all the notebooks in docs/mmm and docs/clv:

```terminal
python scripts/run_notebooks/runner.py --notebooks mmm clv
```

Run a single notebook by relative path within the notebooks directory:

```terminal
python scripts/run_notebooks/runner.py --notebooks mmm/mmm_example.ipynb
```

Run a single notebook by full path from the repo root:

```terminal
python scripts/run_notebooks/runner.py --notebooks docs/source/notebooks/mmm/mmm_example.ipynb
```

Mix directories and individual notebooks:

```terminal
python scripts/run_notebooks/runner.py --notebooks mmm clv/clv_quickstart.ipynb
```

Run all notebooks except those in docs/mmm and docs/clv:

```terminal
python scripts/run_notebooks/runner.py --exclude-dirs mmm clv
```

Run notebooks from index 2 to 5 (3rd to 5th notebook) in notebooks/mmm directory:

```terminal
python scripts/run_notebooks/runner.py --notebooks mmm --start-idx 2 --end-idx 5
```

Print the notebooks a selection resolves to, without running them:

```terminal
python scripts/run_notebooks/runner.py --notebooks mmm --list
```
"""

# Monkey-patch nbclient to handle display_id=None for widget updates.
# This fixes an issue where ipywidgets/tqdm progress bars cause
# "assert display_id is not None" errors in nbclient.
import nbclient.client

_original_output = nbclient.client.NotebookClient.output


def _patched_output(self, outs, msg, display_id, cell_index):
    """Patched output method that catches assertion errors from widget updates."""
    try:
        return _original_output(self, outs, msg, display_id, cell_index)
    except AssertionError:
        # Silently skip messages that cause display_id assertion errors
        # (typically from ipywidgets/tqdm progress bar updates)
        return None


nbclient.client.NotebookClient.output = _patched_output

import argparse
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict
from uuid import uuid4

import papermill
from joblib import Parallel, delayed
from nbformat.notebooknode import NotebookNode
from papermill.iorw import load_notebook_node, write_ipynb

HERE = Path(__file__).parent

KERNEL_NAME: str = "python3"
DOC_SOURCE = Path("docs/source")
NOTEBOOKS_PATH = DOC_SOURCE / "notebooks"

# Guide notebooks live outside `notebooks/` but are rendered on the website
GUIDE_NOTEBOOKS: list[Path] = [
    DOC_SOURCE / "guide" / "benefits" / "model_deployment.ipynb",
    DOC_SOURCE / "guide" / "mmm" / "mmm_learning_path.ipynb",
]

# Notebooks to exclude from testing (relative to repo root)
BLACKLIST: set[str] = {
    "docs/source/notebooks/mmm/mmm_chronos.ipynb",
    # PIE relies on pymc-bart: variable importance and out-of-sample prediction
    # need the real posterior trees, which the mocked sampler never fits (empty
    # `all_trees`), so those cells fail under the mock. Validated via real
    # execution instead; docs render the committed outputs.
    "docs/source/notebooks/pie/pie_example.ipynb",
}


def filter_blacklist(notebooks: list[Path]) -> list[Path]:
    """Remove blacklisted notebooks from the list."""
    return [nb for nb in notebooks if str(nb) not in BLACKLIST]


def filter_dev_notebooks(notebooks: list[Path]) -> list[Path]:
    """Remove dev drafts, which are not part of the rendered website."""
    return [nb for nb in notebooks if "dev" not in nb.parts[:-1]]


def discover_notebooks() -> list[Path]:
    """All website notebooks the runner could test, before exclusions.

    Searches recursively so notebooks in new subdirectories are picked up,
    unlike the previous one-level glob that silently skipped `dev/`.
    """
    notebooks = [
        nb
        for nb in NOTEBOOKS_PATH.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in nb.parts
    ]
    notebooks.extend(GUIDE_NOTEBOOKS)
    return filter_dev_notebooks(sorted(notebooks))


INJECTED_CODE_FILE = HERE / "injected.py"
INJECTED_CODE = INJECTED_CODE_FILE.read_text()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def generate_random_id() -> str:
    return str(uuid4())


def clear_cell_outputs(cells: list) -> None:
    """Clear all outputs from cells to avoid widget state issues with nbclient."""
    for cell in cells:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def inject_pymc_sample_mock_code(cells: list) -> None:
    # Clear outputs first to avoid nbclient display_id assertion errors
    # caused by saved widget state from ipywidgets/tqdm progress bars
    clear_cell_outputs(cells)

    cells.insert(
        0,
        NotebookNode(
            id=f"code-injection-{generate_random_id()}",
            execution_count=sum(map(ord, "Mock pm.sample")),
            cell_type="code",
            metadata={"tags": []},
            outputs=[],
            source=INJECTED_CODE,
        ),
    )


def mock_run(notebook_path: Path, kernel_name: str = KERNEL_NAME) -> None:
    nb = load_notebook_node(str(notebook_path))
    inject_pymc_sample_mock_code(nb.cells)
    with NamedTemporaryFile(suffix=".ipynb") as f:
        write_ipynb(nb, f.name)
        desc = f"Mocked {notebook_path.name}"
        papermill.execute_notebook(
            input_path=f.name,
            output_path=None,
            progress_bar=dict(desc=desc),
            kernel_name=kernel_name,
            cwd=notebook_path.parent,
        )


def actual_run(notebook_path: Path, kernel_name: str = KERNEL_NAME) -> None:
    papermill.execute_notebook(
        input_path=notebook_path,
        output_path=None,
        kernel_name=kernel_name,
        progress_bar={"desc": f"Running {notebook_path.name}"},
        cwd=notebook_path.parent,
    )


def run_notebook(
    notebook_path: Path, mock: bool = True, kernel_name: str = KERNEL_NAME
) -> None:
    logging.info(f"Running notebook: {notebook_path.name}")
    run = mock_run if mock else actual_run

    try:
        run(notebook_path, kernel_name=kernel_name)
    except Exception as e:
        logging.error(f"Error running notebook: {notebook_path.name}")
        raise e


class RunParams(TypedDict):
    notebook_path: Path
    mock: bool
    kernel_name: str


def run_parameters(
    notebook_paths: list[Path], kernel_name: str = KERNEL_NAME
) -> list[RunParams]:
    def to_mock(notebook_path: Path) -> RunParams:
        return RunParams(
            notebook_path=notebook_path, mock=True, kernel_name=kernel_name
        )

    return [to_mock(notebook_path) for notebook_path in notebook_paths]


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run notebooks.")
    parser.add_argument(
        "--notebooks",
        nargs="+",
        type=str,
        help="List of notebooks to run. If not provided, all notebooks will be run.",
    )
    parser.add_argument(
        "--exclude-dirs",
        nargs="+",
        type=str,
        help="List of directories to exclude (e.g., mmm clv)",
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Index of the notebook to start from (inclusive).",
    )
    parser.add_argument(
        "--end-idx",
        type=int,
        default=None,
        help="Index of the notebook to end at (exclusive).",
    )
    parser.add_argument(
        "--kernel",
        type=str,
        default=KERNEL_NAME,
        help=f"Jupyter kernel name to use (default: {KERNEL_NAME}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the resolved notebooks, one per line, and exit.",
    )
    parser.add_argument(
        "--parallel/no-parallel",
        dest="parallel",
        action="store_true",
        default=False,
    )
    return parser.parse_args(argv)


def expand_directories(notebooks):
    expanded = []
    for notebook in notebooks:
        path = NOTEBOOKS_PATH / notebook
        if path.is_dir():
            logging.info(f"Expanding directory: {path}")
            expanded.extend(path.glob("*.ipynb"))
        elif path.is_file():
            expanded.append(path)
        elif notebook.is_file():
            expanded.append(notebook)
        else:
            logging.warning(f"Notebook not found: {notebook}")
    return expanded


def select_notebooks(
    notebooks: list[str | Path] | None = None,
    exclude_dirs: list[str] | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> list[Path]:
    """Resolve a CLI-style selection to the final list of notebooks to run."""
    to_run = [Path(nb) for nb in notebooks] if notebooks else discover_notebooks()
    to_run = expand_directories(to_run)
    to_run = filter_blacklist(to_run)
    to_run = filter_dev_notebooks(to_run)
    if exclude_dirs:
        excluded_paths = {NOTEBOOKS_PATH / directory for directory in exclude_dirs}
        to_run = [nb for nb in to_run if nb.parent not in excluded_paths]
    return sorted(to_run)[start_idx:end_idx]


if __name__ == "__main__":
    args = parse_args()
    notebooks_to_run = select_notebooks(
        notebooks=args.notebooks,
        exclude_dirs=args.exclude_dirs,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )

    if args.list:
        for notebook in notebooks_to_run:
            print(notebook)
        raise SystemExit(0)

    def parallel_run():
        return Parallel(n_jobs=-1)(
            delayed(run_notebook)(**run_params)
            for run_params in run_parameters(notebooks_to_run, kernel_name=args.kernel)
        )

    def sequential_run():
        return [
            run_notebook(**run_params)
            for run_params in run_parameters(notebooks_to_run, kernel_name=args.kernel)
        ]

    run = parallel_run if args.parallel else sequential_run

    setup_logging()
    logging.info("Starting notebook runner")
    logging.info(f"Notebooks to run: {notebooks_to_run}")
    results = run()
    del results
    import gc

    gc.collect()

    logging.info("Notebooks run successfully!")
