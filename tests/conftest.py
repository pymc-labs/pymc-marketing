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
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import numpy as np
import pymc as pm
import pytest
from filelock import FileLock
from pymc.testing import mock_sample, mock_sample_setup_and_teardown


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


# Salvaged helper from the closed stack root PR #3148 ("Add recovery tier,
# nightly parameter-recovery workflow, and faster per-PR fit tests",
# branch chore/recovery-marker). Only this fixture was extracted: the
# salvaged test changes (mocked ADVI warn-path in tests/clv/models/
# test_basic.py) need it; the rest of #3148 (recovery marker, tiering,
# mock_pymc_find_map) was not required.
@pytest.fixture
def mock_pymc_fit(mocker):
    """Replace `pm.fit` (the variational fit seam) with prior draws.

    Stands in for the `pm.fit` + `Approximation.sample` chain the wrapper
    performs: whatever `draws` and `chains` the test passes to ``fit`` are
    honored by drawing from the sampling model's own priors via
    `pymc.testing.mock_sample`, so no graph optimization or gradient
    compilation ever runs::

        def test_something(mock_pymc_fit):
            idata = model.fit(data, method="advi", draws=10)
    """

    def fake_fit(*args, **kwargs):
        fake_approx = mocker.Mock(name="pm.fit")

        def fake_sample(**sample_kwargs):
            return mock_sample(
                draws=sample_kwargs.get("draws", 10),
                chains=sample_kwargs.get("chains", 1),
                model=pm.modelcontext(None),
            )

        fake_approx.sample.side_effect = fake_sample
        return fake_approx

    return mocker.patch("pymc.fit", side_effect=fake_fit)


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
