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
import json
import os
from pathlib import Path

import pytest
from pymc.testing import mock_sample_setup_and_teardown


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


# pytest_split.plugin.STORE_DURATIONS_SETUP_AND_TEARDOWN_THRESHOLD, copied so the suite does not depend on it
SETUP_AND_TEARDOWN_LIMIT = 600
_durations: dict[str, float] = {}
_ran: set[str] = set()


def pytest_runtest_logreport(report):
    """Sum each test's setup, call and teardown time as pytest-split's --store-durations does.

    Under pytest-xdist the controller receives every worker's reports.
    """
    if report.duration < 0 or (
        report.when != "call" and report.duration > SETUP_AND_TEARDOWN_LIMIT
    ):
        return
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


mock_pymc_sample = pytest.fixture(scope="module")(mock_sample_setup_and_teardown)
