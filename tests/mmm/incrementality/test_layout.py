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
"""The package's own layout: one-way imports, in layer order."""

import ast
from pathlib import Path

import pytest

import pymc_marketing.mmm.incrementality as incrementality_module

PACKAGE = Path(incrementality_module.__file__).parent
PACKAGE_PATH = "pymc_marketing.mmm.incrementality"

# A module may import from an earlier layer only.  ``fitted`` holds the protocol
# the functions type their state against and is below every layer.
LAYERS = [
    ["fitted"],
    ["arguments", "periods", "posterior", "reducers"],
    ["kernel", "readouts", "results"],
    ["guards", "preparation", "reduction", "spend"],
    ["carryover", "pipeline"],
    ["allocation", "closed_form"],
]
LAYER_OF = {name: index for index, names in enumerate(LAYERS) for name in names}

SUBMODULES = sorted(
    path.stem for path in PACKAGE.glob("*.py") if path.name != "__init__.py"
)


def imported_submodules(path: Path) -> set[str]:
    """The package's own modules that *path* imports from, however it writes them."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:  # from . import x, from .periods import x
                found.update(
                    [node.module.split(".")[0]]
                    if node.module
                    else [alias.name for alias in node.names]
                )
            elif node.module == PACKAGE_PATH:
                found.add("__init__")
            elif node.module and node.module.startswith(f"{PACKAGE_PATH}."):
                found.add(node.module.removeprefix(f"{PACKAGE_PATH}."))
            elif node.module == PACKAGE_PATH.rsplit(".", 1)[0]:
                # from pymc_marketing.mmm import incrementality
                found.update(
                    "__init__" for alias in node.names if alias.name == "incrementality"
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE_PATH):
                    found.add(
                        alias.name.removeprefix(PACKAGE_PATH).lstrip(".") or "__init__"
                    )
    return found


def test_every_submodule_has_a_layer():
    """A new submodule has to be placed in the layering, not left out of it."""
    assert set(SUBMODULES) == set(LAYER_OF)


@pytest.mark.parametrize("name", SUBMODULES)
def test_a_submodule_does_not_import_the_package_root(name):
    """The root holds the class and imports the submodules, so this would be a cycle."""
    assert "__init__" not in imported_submodules(PACKAGE / f"{name}.py")


@pytest.mark.parametrize("name", SUBMODULES)
def test_a_submodule_imports_earlier_layers_only(name):
    """Every import runs one way, which is what keeps the package acyclic."""
    too_late = {
        other
        for other in imported_submodules(PACKAGE / f"{name}.py")
        if LAYER_OF.get(other, len(LAYERS)) >= LAYER_OF[name]
    }
    assert not too_late, f"{name} imports {sorted(too_late)}, not from an earlier layer"
