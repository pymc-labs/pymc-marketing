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
import sys
from pathlib import Path

import pytest

# Add scripts to path for import
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from merge_test_durations import main


def _run(root, name, **groups):
    """Lay out one CI run's artifacts as ``gh run download --pattern`` does."""
    for group, durations in groups.items():
        artifact = root / name / f"durations-latest-{group}"
        artifact.mkdir(parents=True)
        (artifact / "durations.json").write_text(json.dumps(durations))
    return root / name


def test_merge_writes_the_median_of_the_measured_tests(tmp_path):
    durations = tmp_path / ".test_durations"
    durations.write_text(json.dumps({"t::a": 9.0, "t::b": 9.0, "t::gone": 9.0}))
    runs = [
        _run(tmp_path, "1", g1={"t::a": 1.0}, g2={"t::b": 2.0}),
        _run(tmp_path, "2", g1={"t::a": 3.0}),
        _run(tmp_path, "3", g1={"t::a": 8.0}, g2={"t::b": 4.0}),
    ]

    main(durations, *runs)

    # a is the median of three runs, b of two; a test no run measured is dropped
    assert json.loads(durations.read_text()) == {"t::a": 3.0, "t::b": 3.0}


@pytest.mark.parametrize("measured", [{}, {"t::a": 1.0}])
def test_merge_refuses_when_too_few_tests_are_measured(tmp_path, measured):
    durations = tmp_path / ".test_durations"
    before = json.dumps({"t::a": 9.0, "t::b": 9.0, "t::c": 9.0})
    durations.write_text(before)
    runs = [_run(tmp_path, "1", g1=measured)]

    with pytest.raises(SystemExit):
        main(durations, *runs)
    assert durations.read_text() == before
