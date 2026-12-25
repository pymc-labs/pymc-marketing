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
"""Classify the changes that triggered notebook CI and pick the matrix.

Used by the `changes` job in ``.github/workflows/test_notebook.yml``. The
modes are:

- ``full``: any environment-affecting change (package code, tests, scripts,
  data, workflow and action files, dependency files, LFS assets) runs the
  whole matrix. Pushes to ``main`` always run the full matrix.
- ``selective``: a pull request that only touches website notebooks runs
  just those notebooks, in a single job.
- ``skip``: a pull request whose runnable changes contain no notebooks has
  nothing to run.

Job outputs are written to ``$GITHUB_OUTPUT`` as ``name=value`` lines; the
matrix must be a single line because every output line has to have that
form.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

# Website notebooks the runner executes, both under notebooks/ and the
# guide notebooks rendered on the website.
NOTEBOOK_RE = re.compile(r"^docs/source/(notebooks|guide)/.*\.ipynb$")
# Changes that affect how notebooks run, so they always get the full matrix.
ENV_RE = re.compile(
    r"^(?:pymc_marketing/|tests/|scripts/run_notebooks/|data/|\.github/)"
    r"|^(?:pyproject\.toml|\.gitattributes)$"
    r"|\.nc$"
)

MATRIX_FILE = Path(__file__).parent / "ci_matrix.json"


def full_matrix_one_line() -> str:
    """Return the committed matrix as a single-line JSON string."""
    with MATRIX_FILE.open() as f:
        return json.dumps(json.load(f))


def git(*args: str) -> list[str]:
    """Run a git command and return its stdout as a list of lines."""
    git_path = shutil.which("git")
    if git_path is None:
        raise RuntimeError("git must be on PATH")
    out = subprocess.run(  # noqa: S603 - fixed path, internal arguments
        [git_path, *args], capture_output=True, text=True, check=True
    ).stdout
    return out.splitlines()


def selective_notebooks(runnable: list[str]) -> list[str]:
    """Return the runnable changed files that are website notebooks."""
    return sorted(f for f in runnable if NOTEBOOK_RE.match(f))


def classify(event: str, changed: list[str], runnable: list[str]) -> tuple[str, str]:
    """Pick the CI mode and matrix for the triggering event and files.

    Parameters
    ----------
    event : str
        The ``GITHUB_EVENT_NAME`` of the run.
    changed : list[str]
        Every changed file, including deletions. A deleted environment
        file still affects how notebooks run.
    runnable : list[str]
        The changed files excluding deletions. A deleted notebook cannot
        run.

    Returns
    -------
    tuple[str, str]
        The mode (``full``, ``selective``, or ``skip``) and the job matrix
        as a single-line JSON string.

    """
    full_matrix = full_matrix_one_line()

    notebooks = selective_notebooks(runnable)
    env_changed = [f for f in changed if ENV_RE.search(f)]

    if event != "pull_request" or env_changed:
        mode = "full"
    elif notebooks:
        mode = "selective"
    else:
        mode = "skip"

    if mode == "selective":
        matrix = json.dumps(
            {"include": [{"split": "--notebooks " + " ".join(notebooks), "lfs": True}]}
        )
    else:
        matrix = full_matrix

    return mode, matrix


def write_outputs(mode: str, matrix: str) -> None:
    """Write the job outputs; every line must be a single ``name=value``."""
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"mode={mode}\n")
        f.write(f"matrix={matrix}\n")


def _is_merge_commit() -> bool:
    """Return whether the checked-out HEAD has more than one parent."""
    return len(git("log", "--format=%P", "-1", "HEAD")[0].split()) >= 2


def _log_mode(event: str, mode: str, changed: list[str], runnable: list[str]) -> None:
    """Log the classification to the run log."""
    if event != "pull_request":
        print(f"Event is {event}: full matrix")
    elif mode == "full":
        env_changed = [f for f in changed if ENV_RE.search(f)]
        print(f"Environment-affecting changes: {env_changed}")
    elif mode == "selective":
        notebooks = selective_notebooks(runnable)
        print(f"Notebook-only PR, running: {notebooks}")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("## Selective notebook run\n")
            f.write(
                "This PR changes only notebooks, so CI runs just the"
                " changed notebooks:\n"
            )
            for nb in notebooks:
                f.write(f"- `{nb}`\n")
    else:
        print("Nothing to run: no environment changes and no runnable notebooks")


def main() -> None:
    """Classify the run and write the ``mode`` and ``matrix`` outputs."""
    event = os.environ["GITHUB_EVENT_NAME"]
    if event != "pull_request":
        mode, matrix = classify(event, [], [])
        _log_mode(event, mode, [], [])
        write_outputs(mode, matrix)
        return

    if not _is_merge_commit():
        # GitHub checks out the PR head commit instead of a merge commit
        # when the PR does not merge cleanly, and then HEAD^1 is the
        # previous commit on the PR branch. Diffing that would cover only
        # the last commit, so fail safe to the full matrix.
        print("No merge commit: full matrix")
        write_outputs("full", full_matrix_one_line())
        return

    # HEAD is GitHub's merge commit and HEAD^1 is the tip of the base
    # branch, so the diff covers every change in the PR. A depth-2 checkout
    # provides both commits.
    changed = git("diff", "--name-only", "HEAD^1", "HEAD")
    runnable = git("diff", "--name-only", "--diff-filter=d", "HEAD^1", "HEAD")

    mode, matrix = classify(event, changed, runnable)
    _log_mode(event, mode, changed, runnable)
    write_outputs(mode, matrix)


if __name__ == "__main__":
    main()
