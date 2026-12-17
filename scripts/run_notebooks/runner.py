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

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from tempfile import gettempdir
from typing import TypedDict
from uuid import uuid4

import nbclient
import nbformat
from joblib import Parallel, delayed
from nbclient.exceptions import CellExecutionError
from nbformat.notebooknode import NotebookNode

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
    """Clear saved outputs from cells so stale widget state is not replayed."""
    for cell in cells:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def inject_pymc_sample_mock_code(cells: list) -> None:
    # Clear outputs first so saved widget state from ipywidgets/tqdm
    # progress bars is not replayed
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


# Per-cell execution cap in seconds. Bounds a hung kernel instead of
# letting it stall the job until CI reaps it. Generous against the
# slowest legit cells (the mocked MMM cross-validation loops run a few
# minutes per cell).
CELL_TIMEOUT_SECONDS: int = 900


def cell_durations(nb) -> list[dict]:
    """Per-cell execution seconds from nbclient's recorded timing metadata.

    nbclient stamps each executed cell with iopub/shell timestamps in
    ``cell.metadata.execution``; busy -> idle spans execution plus output
    flush. Cells without both timestamps (e.g. never executed) are skipped.
    """

    def parse(ts: str):
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))

    durations = []
    for index, cell in enumerate(nb.cells):
        execution = cell.metadata.get("execution", {})
        busy = execution.get("iopub.status.busy")
        idle = execution.get("iopub.status.idle")
        if busy is None or idle is None:
            continue
        try:
            seconds = (parse(idle) - parse(busy)).total_seconds()
        except (TypeError, ValueError):
            continue
        durations.append({"cell": index, "seconds": round(seconds, 3)})
    return durations


def execute_notebook(
    nb, notebook_path: Path, kernel_name: str = KERNEL_NAME
) -> list[dict]:
    """Execute an in-memory notebook with nbclient, in the notebook's directory.

    Returns per-cell durations (see :func:`cell_durations`).
    """
    # store_widget_state stays at its default (True): setting it to False
    # crashes nbclient 0.11 on widget updates (KeyError in the widget
    # output hook, which assumes widget_state was populated)
    client = nbclient.NotebookClient(
        nb,
        kernel_name=kernel_name,
        timeout=CELL_TIMEOUT_SECONDS,
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    try:
        client.execute()
    except CellExecutionError:
        # Keep the partially executed notebook (outputs up to the failing
        # cell) for debugging; nbclient mutates the node in place
        # gettempdir() returns str, so wrap it for the / operator
        failed_path = Path(gettempdir()) / f"failed-{notebook_path.name}"
        nbformat.write(nb, failed_path)
        logging.error(f"Partially executed notebook written to {failed_path}")
        raise
    return cell_durations(nb)


def mock_run(notebook_path: Path, kernel_name: str = KERNEL_NAME) -> list[dict]:
    nb = nbformat.read(notebook_path, as_version=4)
    inject_pymc_sample_mock_code(nb.cells)
    return execute_notebook(nb, notebook_path, kernel_name=kernel_name)


def actual_run(notebook_path: Path, kernel_name: str = KERNEL_NAME) -> list[dict]:
    nb = nbformat.read(notebook_path, as_version=4)
    return execute_notebook(nb, notebook_path, kernel_name=kernel_name)


def run_notebook(
    notebook_path: Path, mock: bool = True, kernel_name: str = KERNEL_NAME
) -> dict:
    """Run one notebook; return wall-clock seconds plus per-cell durations."""
    # Parallel workers (loky) do not inherit the main process's logging
    # config; basicConfig is a no-op when already configured.
    setup_logging()
    logging.info(f"Running notebook: {notebook_path.name}")
    run = mock_run if mock else actual_run

    start = time.perf_counter()
    try:
        cells = run(notebook_path, kernel_name=kernel_name)
    except Exception as e:
        logging.error(f"Error running notebook: {notebook_path.name}")
        raise e
    elapsed = time.perf_counter() - start
    logging.info(f"Finished notebook: {notebook_path.name} in {elapsed:.1f}s")
    return {
        "notebook": str(notebook_path),
        "seconds": round(elapsed, 3),
        "cells": cells,
    }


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
        help="Run notebooks in parallel using all cores (overridden by --jobs).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            "Number of notebooks to run concurrently (1 = sequential, "
            "-1 = all cores). Preferred over --parallel: bounds kernel "
            "count/memory on fixed-size CI runners."
        ),
    )
    parser.add_argument(
        "--durations-file",
        type=str,
        default=None,
        help="Write per-notebook durations (seconds) as JSON to this path.",
    )
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs != -1 and args.jobs < 1:
        parser.error("--jobs must be >= 1, or -1 for all cores")
    return args


def effective_n_jobs(parallel: bool, jobs: int | None) -> int:
    """Resolve --parallel/--jobs to a joblib n_jobs value (1 = sequential)."""
    if jobs is not None:
        return jobs
    return -1 if parallel else 1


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

    def collect_results(n_jobs: int, results: list[dict]) -> None:
        """Append each completed notebook's result to ``results`` as it finishes."""
        params = run_parameters(notebooks_to_run, kernel_name=args.kernel)
        if n_jobs == 1:
            for run_params in params:
                results.append(run_notebook(**run_params))
        else:
            completed = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(run_notebook)(**run_params) for run_params in params
            )
            for result in completed:
                results.append(result)

    def write_durations(results: list[dict]) -> None:
        if args.durations_file is None:
            return
        by_notebook = {result["notebook"]: result for result in results}
        Path(args.durations_file).write_text(json.dumps(by_notebook, indent=2))
        logging.info(f"Wrote notebook durations to {args.durations_file}")

    def log_summary(results: list[dict], wall: float, n_jobs: int) -> None:
        total = sum(result["seconds"] for result in results)
        logging.info(
            f"Completed {len(results)}/{len(notebooks_to_run)} notebooks in "
            f"{wall:.1f}s wall ({total:.1f}s sum of per-notebook wall times; "
            f"inflated by contention when n_jobs>1; n_jobs={n_jobs})"
        )
        slowest_notebooks = sorted(
            results, key=lambda result: result["seconds"], reverse=True
        )[:10]
        for result in slowest_notebooks:
            logging.info(
                f"Slowest notebook: {result['notebook']} took {result['seconds']:.1f}s"
            )
        slowest_cells = sorted(
            (
                (cell["seconds"], result["notebook"], cell["cell"])
                for result in results
                for cell in result["cells"]
            ),
            reverse=True,
        )[:10]
        for seconds, notebook, cell_index in slowest_cells:
            logging.info(
                f"Slowest cell: {notebook} cell#{cell_index} took {seconds:.1f}s"
            )

    setup_logging()
    logging.info("Starting notebook runner")
    logging.info(f"Notebooks to run: {notebooks_to_run}")
    n_jobs = effective_n_jobs(args.parallel, args.jobs)
    results: list[dict] = []
    start = time.perf_counter()
    try:
        collect_results(n_jobs, results)
    except Exception:
        # Partial durations matter most on failure: record what finished.
        log_summary(results, time.perf_counter() - start, n_jobs)
        write_durations(results)
        raise
    wall = time.perf_counter() - start
    import gc

    gc.collect()

    log_summary(results, wall, n_jobs)
    write_durations(results)
    logging.info("Notebooks run successfully!")
