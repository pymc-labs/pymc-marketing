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
import inspect
import json
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cloudpickle
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pymc as pm
import pytest
from filelock import FileLock
from pymc.testing import mock_sample, mock_sample_setup_and_teardown

# PyMC's blackjax sampler maps chains over CPU devices with `jax.pmap`, and
# `pymc.sampling.jax` asks for those devices through XLA_FLAGS when it is first
# imported. JAX reads the flag once, when its backend starts, so a test that
# runs JAX earlier in the same worker leaves a single device and sampling two
# chains fails. Ask for the devices before any test runs. The flag goes last:
# XLA takes the last count it is given, and PyMC's rewrite of the variable
# drops a flag that follows the count.
os.environ["XLA_FLAGS"] = (
    f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=4"
).strip()

# Workaround for pymc-devs/pytensor#2742: XReduce lacks __props__, so two
# identical xtensor reductions compare unequal in
# pymc.testing.assert_equivalent_model (any model whose config builds a
# reduction, e.g. an R2D2 split summed over dims, fails the save/load
# roundtrip comparison). Applied here so results do not depend on which test
# modules get collected. Remove once that fix ships.
try:
    from pytensor.xtensor.reduction import XReduce

    if getattr(XReduce, "__props__", None) is None:

        def _xreduce_eq(self, other):
            return self is other or (
                type(self) is type(other)
                and (self.binary_op, self.dims) == (other.binary_op, other.dims)
            )

        def _xreduce_hash(self):
            return hash((type(self), self.binary_op, self.dims))

        XReduce.__eq__ = _xreduce_eq
        XReduce.__hash__ = _xreduce_hash
except ImportError:  # pragma: no cover
    pass


def session_artifact(fixture_func):
    """Decorator for a session fixture whose artifact is built once per run.

    xdist workers are separate processes, so a plain ``scope="session"``
    fixture rebuilds on every worker that needs it. This follows the recipe
    from the pytest-xdist documentation ("Making session-scoped fixtures
    execute only once"): the first worker builds under a ``FileLock`` and
    writes the artifact into the run's shared temp directory; the other
    workers load it with ``cloudpickle``. Serial runs take the
    ``worker_id == "master"`` path and build directly.

    Replaces ``@pytest.fixture(scope="session")``::

        @session_artifact
        def fitted_model(blp_panel_small):
            ...expensive fit...
            return model, truth

    The cache key is the fixture's qualified name, so the name must be
    unique across test modules. The decorated fixture must not declare
    ``request`` or ``params``.
    """

    deps = [
        name for name in inspect.signature(fixture_func).parameters if name != "request"
    ]

    @pytest.fixture(scope="session")
    def wrapper(request):
        # not functools.wraps: pytest reads the fixture's parameters through
        # inspect.signature, which follows __wrapped__, and would then try
        # to inject the decorated fixture's dependencies itself
        worker_id = request.getfixturevalue("worker_id")
        tmp_path_factory = request.getfixturevalue("tmp_path_factory")

        def build():
            return fixture_func(*[request.getfixturevalue(p) for p in deps])

        key = re.sub(
            r"<[^>]+>", "", f"{fixture_func.__module__}.{fixture_func.__qualname__}"
        )
        if worker_id == "master":
            return build()
        shared_dir = tmp_path_factory.getbasetemp().parent
        path = shared_dir / f"{key}.pkl"
        with FileLock(str(path) + ".lock"):
            if path.is_file():
                with open(path, "rb") as f:
                    return cloudpickle.load(f)
            artifact = build()
            tmp_path = path.with_suffix(".tmp")
            with open(tmp_path, "wb") as f:
                cloudpickle.dump(artifact, f)
            tmp_path.replace(path)
            return artifact

    wrapper.__name__ = fixture_func.__name__
    wrapper.__doc__ = fixture_func.__doc__
    return wrapper


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow", action="store_true", default=False, help="also run slow tests"
    )
    parser.addoption(
        "--only-slow", action="store_true", default=False, help="only run slow tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")
    config.addinivalue_line(
        "markers", "requires_polars: mark test as requiring polars library"
    )
    config.addinivalue_line(
        "markers", "requires_pyspark: mark test as requiring pyspark library"
    )
    config.addinivalue_line(
        "markers",
        "narwhals: exercises narwhals-backed data paths, applied with "
        "pytestmark in the test module (deselect with '-m \"not narwhals\"')",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        # --run-slow given in cli: do not need to skip any tests
        return

    elif config.getoption("--only-slow"):
        # --only-slow given in cli: need to skip non-slow tests
        skip_fast = pytest.mark.skip(reason="Fast test")
        for item in items:
            if "slow" not in item.keywords:
                item.add_marker(skip_fast)

    else:
        # Default: skip slow tests
        skip_slow = pytest.mark.skip(reason="Slow test, use --run-slow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


@pytest.fixture(scope="module")
def mock_pymc_sample():
    """Mock ``pm.sample`` with prior draws for a whole test module."""
    yield from mock_sample_setup_and_teardown()


@pytest.fixture
def mock_pymc_sample_diverging():
    """``mock_pymc_sample`` for a single fit, carrying a zero ``diverging``
    statistic as a clean NUTS fit would.

    Function-scoped so it is safe in modules that also run real NUTS fits:
    a module-scoped mock would stay active past its consumers and turn
    those fits into prior draws.
    """
    # the upstream helper is a plain generator; wrap it for `with`
    with contextmanager(mock_sample_setup_and_teardown)():
        # the helper's plain mock creates no sample_stats; layer the zero
        # diverging statistic on top for this fit only
        with patch.object(
            pm,
            "sample",
            partial(mock_sample, sample_stats={"diverging": np.zeros}),
        ):
            yield


_durations: dict[str, float] = {}
_ran: set[str] = set()


def pytest_runtest_logreport(report):
    """Sum each test's setup, call and teardown time as pytest-split's --store-durations does.

    Under pytest-xdist the controller receives every worker's reports.
    """
    _durations[report.nodeid] = _durations.get(report.nodeid, 0.0) + report.duration
    # Only a test whose body ran has a duration: not a skipped one, nor one cut short in setup or by a cancel.
    if report.when == "call" and (not report.skipped or hasattr(report, "wasxfail")):
        _ran.add(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    """Write the durations to ``$PYTEST_DURATIONS_OUT``, for scripts/merge_test_durations.py."""
    out = os.environ.get("PYTEST_DURATIONS_OUT")
    # Only the controller writes, or the single process of a run without xdist.
    # An interrupted run writes nothing: pm.sample swallows the interrupt, so the test it stopped looks finished.
    if (
        out
        and exitstatus != pytest.ExitCode.INTERRUPTED
        and not hasattr(session.config, "workerinput")
    ):
        ran = {test: _durations[test] for test in sorted(_ran)}
        Path(out).write_text(json.dumps(ran, indent=2) + "\n")


# Dataframe libraries the Narwhals-based code paths are tested against.
EAGER_BACKENDS = ["pandas", "pandas_pyarrow", "polars", "pyarrow"]
# Accepted by the RFM utilities; the models reject them and ask for a collect.
LAZY_BACKENDS = ["polars_lazy", "duckdb"]
BACKENDS = EAGER_BACKENDS + LAZY_BACKENDS


def _backend_converter(name: str) -> Callable[[pd.DataFrame], Any]:
    """Return a function converting a pandas frame into ``name``'s native frame."""

    def convert(df: pd.DataFrame):
        if name == "pandas":
            return df
        if name == "pandas_pyarrow":
            # What pd.read_parquet(..., dtype_backend="pyarrow") returns.
            pytest.importorskip("pyarrow")
            return df.convert_dtypes(dtype_backend="pyarrow")
        if name in ("polars", "polars_lazy"):
            pl = pytest.importorskip("polars")
            out = pl.from_pandas(df)
            return out.lazy() if name == "polars_lazy" else out
        pa = pytest.importorskip("pyarrow")
        table = pa.Table.from_pandas(df, preserve_index=False)
        if name == "pyarrow":
            return table
        duckdb = pytest.importorskip("duckdb")
        return duckdb.from_arrow(table)

    convert.backend_name = name  # type: ignore[attr-defined]
    return convert


@pytest.fixture(params=BACKENDS)
def to_backend(request) -> Callable[[pd.DataFrame], Any]:
    """Convert a pandas frame into the native frame of the parametrised backend."""
    return _backend_converter(request.param)


@pytest.fixture(params=EAGER_BACKENDS)
def to_eager_backend(request) -> Callable[[pd.DataFrame], Any]:
    """Like ``to_backend``, for the in-memory backends only."""
    return _backend_converter(request.param)


@pytest.fixture(params=LAZY_BACKENDS)
def to_lazy_backend(request) -> Callable[[pd.DataFrame], Any]:
    """Like ``to_backend``, for the lazy backends only."""
    return _backend_converter(request.param)


def collect_sorted(result, by: str | list[str] = "customer_id") -> pd.DataFrame:
    """Materialise any native frame into a pandas frame sorted by ``by``."""
    frame = nw.from_native(result)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    result = frame.sort(by).to_pandas().reset_index(drop=True)
    if any(isinstance(dtype, pd.ArrowDtype) for dtype in result.dtypes):
        # Compare values, not the PyArrow dtypes of the pandas_pyarrow backend.
        result = frame.sort(by).to_arrow().replace_schema_metadata(None).to_pandas()
    return result
